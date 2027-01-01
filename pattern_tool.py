"""Pattern Tool for Blender: outlines -> evenly triangulated cloth pieces with matching seams.

Draw each pattern piece as a flat, closed outline, number the borders that get
sewn together, and this builds the triangle meshes. Both sides of a seam always
get the same number of points. It can then add the loose "stitch" edges that
NeDO (and Blender's own Cloth, with Sewing on) pull together.

Panel: 3D Viewport > N > Pattern.   Guide: pattern_tool.html
"""
bl_info = {
    "name": "Pattern Tool",
    "author": "Gurdit",
    "version": (1, 0, 0),
    "blender": (4, 2, 0),
    "location": "3D Viewport > Sidebar (N) > Pattern",
    "description": "Turn flat outlines into triangulated cloth pieces with matching seams",
    "category": "Mesh",
}

import colorsys
import math

import blf
import bmesh
import bpy
import gpu
import numpy as np
from bpy.props import BoolProperty, FloatProperty, IntProperty, PointerProperty, StringProperty
from bpy_extras.view3d_utils import location_3d_to_region_2d
from gpu_extras.batch import batch_for_shader
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt

SEAM = "pt_seam"      # edge attribute: seam number, 0 = not sewn
SIDE = "pt_side"      # edge attribute on finished pieces: 1 or 2
STITCH = "pt_stitch"  # edge attribute: 1 on stitches this tool added
MAX_POINTS = 150_000


class PatternError(Exception):
    """A problem the user can fix; the message is shown as is."""


# ---------------------------------------------------------------- geometry

def read_loops(obj):
    """Closed border loops of a mesh object, as [(world points, seam numbers)]."""
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        layer = bm.edges.layers.int.get(SEAM)
        border = {e for e in bm.edges if len(e.link_faces) < 2}
        for v in bm.verts:
            n = sum(e in border for e in v.link_edges)
            if n == 1:
                raise PatternError(f"'{obj.name}' is not closed: an outline has a loose end")
            if n > 2:
                raise PatternError(f"'{obj.name}' branches: a point has more than two border edges")
        mw, loops, todo = obj.matrix_world, [], set(border)
        while todo:
            e = min(todo, key=lambda e: e.index)
            start = v = e.verts[0]
            pts, ids = [], []
            while True:
                todo.discard(e)
                pts.append(mw @ v.co)
                ids.append(e[layer] if layer else 0)
                v = e.other_vert(v)
                if v == start:
                    break
                e = next(x for x in v.link_edges if x in border and x != e)
            loops.append((pts, ids))
        if not loops:
            raise PatternError(f"'{obj.name}' has no outline")
        return loops
    finally:
        bm.free()


def flatten(pts, ids, name):
    """Project onto the outline's own plane. Returns (2D points CCW, ids, origin, u, v)."""
    c = sum(pts, Vector()) / len(pts)
    n = Vector()
    for a, b in zip(pts, pts[1:] + pts[:1]):
        n += (a - c).cross(b - c)
    size = max((p - c).length for p in pts)
    if size == 0 or n.length < 1e-6 * size * size:
        raise PatternError(f"'{name}' has no area")
    n.normalize()
    axis = max(range(3), key=lambda i: abs(n[i]))
    # Face the usual view: front (-Y), top (+Z) or right (+X).
    if (n[axis] > 0) == (axis == 1):
        n.negate()
    up = Vector((0, 1, 0)) if axis == 2 else Vector((0, 0, 1))
    u = up.cross(n).normalized()
    v = n.cross(u)
    if max(abs((p - c).dot(n)) for p in pts) > 0.01 * size:
        raise PatternError(f"'{name}' is not flat")
    p2 = [((p - c).dot(u), (p - c).dot(v)) for p in pts]
    area = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(p2, p2[1:] + p2[:1]))
    if area < 0:  # reverse; edge i then runs from point i to i+1 again
        p2 = p2[::-1]
        ids = ids[::-1][1:] + ids[::-1][:1]
    return p2, ids, c, u, v


def turn(a, b, c):
    """Change of direction at b, in radians."""
    d = math.atan2(c[1] - b[1], c[0] - b[0]) - math.atan2(b[1] - a[1], b[0] - a[0])
    return abs((d + math.pi) % (2 * math.pi) - math.pi)


def length(line):
    return sum(math.dist(a, b) for a, b in zip(line, line[1:]))


def split_loop(p2, ids, corner):
    """Cut a loop at corners and seam changes. Returns runs: dicts of id, parts, turns."""
    n = len(p2)
    turns = [turn(p2[i - 1], p2[i], p2[(i + 1) % n]) for i in range(n)]
    change = [ids[i - 1] != ids[i] for i in range(n)]
    cuts = [i for i in range(n) if change[i] or turns[i] > corner]
    first = next((i for i in cuts if change[i]), cuts[0] if cuts else 0)
    cuts = sorted({(i - first) % n for i in cuts} | {0}) + [n]
    runs = []
    for a, b in zip(cuts, cuts[1:]):
        part = [p2[(first + k) % n] for k in range(a, b + 1)]
        num = ids[(first + a) % n]
        if runs and num and runs[-1]["id"] == num:
            runs[-1]["parts"].append(part)
            runs[-1]["turns"].append(turns[(first + a) % n])
        else:
            runs.append({"id": num, "parts": [part], "turns": []})
    return runs


def resample(line, n):
    """n+1 evenly spaced points along a polyline, both ends kept."""
    d = [0.0]
    for a, b in zip(line, line[1:]):
        d.append(d[-1] + math.dist(a, b))
    t = np.linspace(0, d[-1], n + 1)
    xy = np.column_stack([np.interp(t, d, [p[k] for p in line]) for k in (0, 1)])
    out = [tuple(map(float, p)) for p in xy]
    out[0], out[-1] = tuple(line[0]), tuple(line[-1])
    return out


def share(total, lengths):
    """Split `total` segments between parts in proportion to length, at least 1 each."""
    spare, whole = total - len(lengths), sum(lengths)
    exact = [spare * x / whole for x in lengths]
    out = [int(x) for x in exact]
    for i in sorted(range(len(out)), key=lambda i: out[i] - exact[i])[:spare - sum(out)]:
        out[i] += 1
    return [x + 1 for x in out]


def inside_and_clear(pts, poly, gap):
    """Mask of points inside the polygon and at least `gap` from its border."""
    a = np.asarray(poly)
    b = np.roll(a, -1, axis=0)
    keep = np.empty(len(pts), bool)
    for s in range(0, len(pts), 4000):
        p = pts[s:s + 4000, None, :]
        up = (a[:, 1] > p[..., 1]) != (b[:, 1] > p[..., 1])
        dy = np.where(b[:, 1] == a[:, 1], 1, b[:, 1] - a[:, 1])
        hit = p[..., 0] < (b[:, 0] - a[:, 0]) * (p[..., 1] - a[:, 1]) / dy + a[:, 0]
        odd = (up & hit).sum(1) % 2 == 1
        ab = b - a
        t = np.clip(((p - a) * ab).sum(2) / np.maximum((ab * ab).sum(1), 1e-20), 0, 1)
        near = ((p - (a + t[..., None] * ab)) ** 2).sum(2).min(1)
        keep[s:s + 4000] = odd & (near > gap * gap)
    return keep


def triangulate(border, step, name):
    """Fill a 2D border with a staggered grid and triangulate. Border points come first."""
    arr = np.asarray(border)
    lo, hi = arr.min(0), arr.max(0)
    mid, row = (lo + hi) / 2, step * math.sqrt(3) / 2
    nx, ny = (int((hi[0] - lo[0]) / step / 2) + 2, int((hi[1] - lo[1]) / row / 2) + 2)
    if 4 * nx * ny > MAX_POINTS:
        raise PatternError(f"'{name}' would need over {MAX_POINTS:,} points: raise Point Spacing")
    grid = np.array([(mid[0] + (i + (j % 2) / 2) * step, mid[1] + j * row)
                     for j in range(-ny, ny + 1) for i in range(-nx - 1, nx + 1)])
    grid = grid[inside_and_clear(grid, border, 0.6 * step)]
    pts = [Vector(p) for p in border] + [Vector(map(float, p)) for p in grid]
    nb = len(border)
    out, _, tris, orig, _, _ = delaunay_2d_cdt(pts, [], [list(range(nb))], 1, 1e-4 * step)
    if len(out) != len(pts) or any(len(o) != 1 for o in orig):
        raise PatternError(f"'{name}' crosses or touches itself")
    back = [o[0] for o in orig]
    faces = []
    for t in tris:
        a, b, c = (back[i] for i in t)
        if (pts[b] - pts[a]).cross(pts[c] - pts[a]) < 0:
            b, c = c, b
        faces.append((a, b, c))
    return pts, faces


# ------------------------------------------------------------------- build

def build_pieces(context, outlines, step, corner):
    """Make one mesh object per outline loop. Returns (objects, summary lines)."""
    pieces, seams = [], {}
    for obj in outlines:
        loops = read_loops(obj)
        for k, (pts, ids) in enumerate(loops):
            name = obj.name.removesuffix("_outline") + (f"_{k + 1}" if len(loops) > 1 else "") + "_piece"
            p2, ids, c, u, v = flatten(pts, ids, name)
            others = [q for j, (q, _) in enumerate(loops) if j != k]
            for q in others:
                f = np.array([((q[0] - c).dot(u), (q[0] - c).dot(v))])
                if inside_and_clear(f, p2, 0)[0]:
                    raise PatternError(f"'{obj.name}' has a hole. Holes are not supported: "
                                       "cut the piece in two through the hole")
            runs = split_loop(p2, ids, corner)
            pieces.append({"name": name, "obj": obj, "runs": runs, "c": c, "u": u, "v": v})

    def sides():
        found = {}
        for p in pieces:
            for r in p["runs"]:
                if r["id"]:
                    found.setdefault(r["id"], []).append((p, r))
        return found

    for num, found in sides().items():  # one border folded on itself = a dart
        if len(found) == 1 and found[0][1]["turns"]:
            p, r = found[0]
            at = max(range(len(r["turns"])), key=lambda i: r["turns"][i]) + 1
            i = p["runs"].index(r)
            p["runs"][i:i + 1] = [
                {"id": num, "parts": r["parts"][:at], "turns": r["turns"][:at - 1]},
                {"id": num, "parts": r["parts"][at:], "turns": r["turns"][at:]}]

    notes = []
    for num, found in sorted(sides().items()):
        if len(found) != 2:
            where = ", ".join(p["name"] for p, _ in found)
            raise PatternError(f"Seam {num} is on {len(found)} border(s) ({where}); it needs exactly 2")
        size = [sum(map(length, r["parts"])) for _, r in found]
        n = max(round(max(size) / step), *(len(r["parts"]) for _, r in found))
        for side, (_, r) in enumerate(found, 1):
            r["n"], r["side"] = n, side
        seams[num] = n
        off = abs(size[0] - size[1]) / max(size)
        notes.append(f"Seam {num}: {n + 1} points, {size[0] * 100:.1f} / {size[1] * 100:.1f} cm"
                     + (f"  ({off:.0%} difference)" if off > 0.03 else ""))

    built = []
    for p in pieces:
        border, tags = [], []
        for r in p["runs"]:
            lens = [length(q) for q in r["parts"]]
            counts = share(r["n"], lens) if r["id"] else [max(1, round(x / step)) for x in lens]
            if len(p["runs"]) == 1 and len(r["parts"]) == 1:
                counts = [max(8, counts[0])]
            for part, n in zip(r["parts"], counts):
                border += resample(part, n)[:-1]
                tags += [(r["id"], r.get("side", 0))] * n
        pts, faces = triangulate(border, step, p["name"])
        built.append((p, pts, faces, tags))

    objects = []  # nothing is created until every piece has succeeded
    for p, pts, faces, tags in built:
        arr = np.array([tuple(q) for q in pts])
        lo, hi = arr.min(0), arr.max(0)
        mid = (lo + hi) / 2
        me = bpy.data.meshes.new(p["name"])
        u, v = p["u"], p["v"]
        me.from_pydata([u * float(x - mid[0]) + v * float(y - mid[1]) for x, y in arr], [], faces)
        uv = me.uv_layers.new(name="Pattern")
        size = float(max(hi - lo))
        for loop in me.loops:
            uv.data[loop.index].uv = (arr[loop.vertex_index] - lo) / size
        tag = {}
        nb = len(tags)
        for i, t in enumerate(tags):
            tag[frozenset((i, (i + 1) % nb))] = t
        vals = [tag.get(frozenset(e.vertices), (0, 0)) for e in me.edges]
        for name, k in ((SEAM, 0), (SIDE, 1)):
            me.attributes.new(name, "INT", "EDGE").data.foreach_set("value", [x[k] for x in vals])
        ob = bpy.data.objects.new(p["name"], me)
        ob.location = p["c"] + u * float(mid[0]) + v * float(mid[1])
        (p["obj"].users_collection or [context.scene.collection])[0].objects.link(ob)
        objects.append(ob)
    return objects, notes


def ordered_path(edges, num):
    """Vertices along a chain of edges, end to end."""
    links = {}
    for e in edges:
        for v in e.verts:
            links.setdefault(v, []).append(e)
    ends = [v for v, es in links.items() if len(es) == 1]
    if len(ends) != 2:
        raise PatternError(f"Seam {num} is broken up: was the mesh edited, or a piece included twice?")
    v, e, out = ends[0], None, [ends[0]]
    while True:
        e = next((x for x in links[v] if x != e), None)
        if e is None:
            break
        v = e.other_vert(v)
        out.append(v)
    if len(out) != len(links):
        raise PatternError(f"Seam {num} is broken up: was the mesh edited, or a piece included twice?")
    return out


def add_stitches(mesh, flip):
    """Replace this tool's stitches in a joined mesh. Returns (count, seams, unsure seams)."""
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        layers = bm.edges.layers.int
        seam, side = layers.get(SEAM), layers.get(SIDE)
        if not seam or not side:
            raise PatternError("These meshes have no seam information: use Create Pieces first")
        mark = layers.get(STITCH) or layers.new(STITCH)
        old = [e for e in bm.edges if e[mark] and not e.link_faces]
        bmesh.ops.delete(bm, geom=old, context="EDGES")
        groups = {}
        for e in bm.edges:
            if e[seam]:
                groups.setdefault(e[seam], {}).setdefault(e[side], []).append(e)
        if not groups:
            raise PatternError("No seams are marked on these pieces")
        missing = flip - set(groups)
        if missing:
            raise PatternError(f"Flip Seams: there is no seam {min(missing)}")
        made, unsure = 0, []
        for num, both in sorted(groups.items()):
            if len(both) != 2:
                raise PatternError(f"Seam {num} has only one side here: select every piece it joins")
            a, b = (ordered_path(both[k], num) for k in sorted(both))
            if len(a) != len(b):
                raise PatternError(f"Seam {num} has {len(a)} points on one side and {len(b)} on the other")
            same = sum((x.co - y.co).length_squared for x, y in zip(a, b))
            back = sum((x.co - y.co).length_squared for x, y in zip(a, reversed(b)))
            da, db = a[-1].co - a[0].co, b[-1].co - b[0].co
            shared = set(a) & set(b)
            if shared:  # dart: the tip is one point on both sides
                tip = shared.pop()
                reverse = a.index(tip) != b.index(tip)
            else:
                reverse = back < same
                if abs(da.dot(db)) < 0.5 * da.length * db.length:  # over 60 degrees apart
                    unsure.append(num)
            if reverse != (num in flip):
                b.reverse()
            for x, y in zip(a, b):
                if x != y and not bm.edges.get((x, y)):
                    e = bm.edges.new((x, y))
                    e[mark] = 1
                    made += 1
        bm.to_mesh(mesh)
        mesh.update()
        return made, len(groups), unsure
    finally:
        bm.free()


# ---------------------------------------------------------------- helpers

def is_outline(o):
    return o.type == "MESH" and SEAM in o.data.attributes and SIDE not in o.data.attributes


def seam_borders(context):
    """{seam number: number of separate borders} over the visible outlines."""
    count = {}
    for o in context.visible_objects:
        if not is_outline(o):
            continue
        for num, chains in chains_of(o).items():
            count[num] = count.get(num, 0) + len(chains)
    return count


def chains_of(o):
    """{seam number: [chain of (co, co) edges]} in local space; works in Edit Mode."""
    edit = o.mode == "EDIT"
    bm = bmesh.from_edit_mesh(o.data) if edit else bmesh.new()
    if not edit:
        bm.from_mesh(o.data)
    out = {}
    layer = bm.edges.layers.int.get(SEAM)
    if layer:
        todo = {e for e in bm.edges if e[layer]}
        while todo:
            e = todo.pop()
            num, chain, stack = e[layer], [], [e]
            while stack:
                e = stack.pop()
                chain.append(tuple(v.co.copy() for v in e.verts))
                for v in e.verts:
                    for x in v.link_edges:
                        if x in todo and x[layer] == num:
                            todo.discard(x)
                            stack.append(x)
            out.setdefault(num, []).append(chain)
    if not edit:
        bm.free()
    return out


def parse_numbers(text):
    try:
        return {int(x) for x in text.replace(",", " ").split()}
    except ValueError:
        raise PatternError("Flip Seams must be numbers, such as 2, 5") from None


# --------------------------------------------------------------- operators

class PT_OT_prepare(bpy.types.Operator):
    bl_idname = "pattern.prepare"
    bl_label = "Make Outline"
    bl_description = "Turn the selected curves or meshes into outlines you can mark seams on. The originals are kept, hidden"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and any(o.type in {"CURVE", "MESH"} for o in context.selected_objects)

    def execute(self, context):
        dg = context.evaluated_depsgraph_get()
        made = []
        try:
            for o in [o for o in context.selected_objects if o.type in {"CURVE", "MESH"}]:
                if is_outline(o):
                    continue
                me = bpy.data.meshes.new_from_object(o.evaluated_get(dg))
                bm = bmesh.new()
                bm.from_mesh(me)
                size = max(o.dimensions) or 1
                scale = max(abs(s) for s in o.matrix_world.to_scale()) or 1
                bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-4 * size / scale)
                bmesh.ops.delete(bm, geom=[e for e in bm.edges if len(e.link_faces) > 1], context="EDGES")
                bmesh.ops.delete(bm, geom=bm.faces[:], context="FACES_ONLY")
                bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_edges], context="VERTS")
                bm.to_mesh(me)
                bm.free()
                me.name = o.name + "_outline"
                if SEAM not in me.attributes:
                    me.attributes.new(SEAM, "INT", "EDGE")
                new = bpy.data.objects.new(me.name, me)
                new.matrix_world = o.matrix_world
                (o.users_collection or [context.scene.collection])[0].objects.link(new)
                made.append((o, new))
                read_loops(new)
        except PatternError as e:
            for _, new in made:
                bpy.data.meshes.remove(new.data)
            self.report({"ERROR"}, str(e).replace("_outline", ""))
            return {"CANCELLED"}
        if not made:
            self.report({"INFO"}, "Already an outline")
            return {"CANCELLED"}
        for o, new in made:
            o.select_set(False)
            o.hide_set(True)
            new.select_set(True)
            context.view_layer.objects.active = new
        return {"FINISHED"}


class PT_OT_mark(bpy.types.Operator):
    bl_idname = "pattern.mark"
    bl_label = "Mark Seam"
    bl_description = "Give the selected edges this seam number. Every seam needs two borders with the same number"
    bl_options = {"REGISTER", "UNDO"}
    clear: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return context.mode == "EDIT_MESH"

    def execute(self, context):
        s, n = context.scene.pattern_tool, 0
        for o in context.objects_in_mode_unique_data:
            bm = bmesh.from_edit_mesh(o.data)
            if bm.edges.layers.int.get(SIDE):
                self.report({"ERROR"}, "This is a finished piece. Mark seams on the outline instead")
                return {"CANCELLED"}
            layer = bm.edges.layers.int.get(SEAM) or bm.edges.layers.int.new(SEAM)
            for e in bm.edges:
                if e.select and not e.hide:
                    e[layer] = 0 if self.clear else s.number
                    n += 1
            bmesh.update_edit_mesh(o.data, loop_triangles=False, destructive=False)
        if not n:
            self.report({"ERROR"}, "Select the edges along one border first (edge select: 2)")
            return {"CANCELLED"}
        if not self.clear:
            done = seam_borders(context)
            if done.get(s.number, 0) >= 2:
                s.number = next(i for i in range(1, 10000) if i not in done)
        return {"FINISHED"}


class PT_OT_create(bpy.types.Operator):
    bl_idname = "pattern.create"
    bl_label = "Create Pieces"
    bl_description = "Build a triangle mesh from every selected outline. Select all outlines that share seams"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and any(is_outline(o) for o in context.selected_objects)

    def execute(self, context):
        s = context.scene.pattern_tool
        outlines = sorted((o for o in context.selected_objects if is_outline(o)), key=lambda o: o.name)
        try:
            made, notes = build_pieces(context, outlines, s.spacing, s.corner)
        except PatternError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        for o in context.selected_objects:
            o.select_set(False)
        for o in outlines:
            o.hide_set(True)
        for o in made:
            o.select_set(True)
        context.view_layer.objects.active = made[0]
        s.summary = "\n".join(notes)
        tris = sum(len(o.data.polygons) for o in made)
        self.report({"INFO"}, f"{len(made)} piece(s), {tris:,} triangles, {len(notes)} seam(s)")
        return {"FINISHED"}


class PT_OT_stitch(bpy.types.Operator):
    bl_idname = "pattern.stitch"
    bl_label = "Join and Stitch"
    bl_description = "Join the selected pieces and add loose edges along every seam. Place the pieces around the body first. Run again to redo the stitches"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        o = context.active_object
        return context.mode == "OBJECT" and o and o.type == "MESH" and o.select_get() and SIDE in o.data.attributes

    def execute(self, context):
        s, keep = context.scene.pattern_tool, context.active_object
        try:
            flip = parse_numbers(s.flip)
            parts = [o for o in context.selected_objects if o.type == "MESH"]
            odd = next((o for o in parts if SIDE not in o.data.attributes), None)
            if odd:
                raise PatternError(f"'{odd.name}' is not a pattern piece: deselect it")
            busy = next((o for o in parts if o.modifiers), None)
            if busy:
                raise PatternError(f"'{busy.name}' still has a modifier: apply it first")
            # Work on a joined copy, so an error leaves the pieces untouched.
            test = bmesh.new()
            for o in [keep] + [o for o in parts if o != keep]:
                me = o.data.copy()
                me.transform(o.matrix_world)
                test.from_mesh(me)
                bpy.data.meshes.remove(me)
            me = bpy.data.meshes.new("pt_test")
            test.to_mesh(me)
            test.free()
            try:
                made, seams, unsure = add_stitches(me, flip)
            finally:
                bpy.data.meshes.remove(me)
            for o in context.selected_objects:
                if o.type != "MESH":
                    o.select_set(False)
            if len(parts) > 1:
                bpy.ops.object.join()
            bpy.ops.object.transform_apply(location=True, rotation=True, scale=True, isolate_users=True)
            add_stitches(keep.data, flip)
        except PatternError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        text = f"{made} stitches along {seams} seam(s)"
        if unsure:
            self.report({"WARNING"}, text + ". Check the direction of seam " + ", ".join(map(str, unsure)))
        else:
            self.report({"INFO"}, text)
        return {"FINISHED"}


# ---------------------------------------------------------------- interface

class PT_Settings(bpy.types.PropertyGroup):
    spacing: FloatProperty(name="Point Spacing", default=0.011, min=0.0005, soft_max=0.1, unit="LENGTH", precision=4,
                           description="Distance between points. Smaller gives finer folds and slower simulation")
    corner: FloatProperty(name="Corner Angle", default=math.radians(30), min=math.radians(5), max=math.radians(170),
                          subtype="ANGLE", description="Turns sharper than this always keep a point")
    number: IntProperty(name="Seam", default=1, min=1, max=9999)
    flip: StringProperty(name="Flip Seams", description="Seams whose stitches cross, such as: 2, 5. Then run Join and Stitch again")
    show: BoolProperty(name="Show Seam Numbers", default=True)
    summary: StringProperty()


class PT_PT_panel(bpy.types.Panel):
    bl_label = "Pattern Tool"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Pattern"

    def draw(self, context):
        s, col = context.scene.pattern_tool, self.layout.column()
        col.label(text="1. Outline")
        col.operator("pattern.prepare", icon="CURVE_DATA")
        col.separator()
        col.label(text="2. Seams (Edit Mode)")
        row = col.row(align=True)
        row.prop(s, "number")
        row.operator("pattern.mark", text="Mark")
        col.operator("pattern.mark", text="Clear Selected").clear = True
        col.prop(s, "show")
        bad = [(n, c) for n, c in sorted(seam_borders(context).items()) if c != 2]
        for n, c in bad[:6]:
            col.label(text=f"Seam {n}: {c} border{'s' * (c != 1)}", icon="ERROR" if c > 2 else "INFO")
        col.separator()
        col.label(text="3. Pieces")
        col.prop(s, "spacing")
        col.prop(s, "corner")
        col.operator("pattern.create", icon="MESH_DATA")
        if s.summary:
            box = col.box().column(align=True)
            for line in s.summary.split("\n"):
                box.label(text=line)
        col.separator()
        col.label(text="4. Stitches")
        col.prop(s, "flip")
        col.operator("pattern.stitch", icon="AUTOMERGE_ON")


def draw_seams():
    context = bpy.context
    s = getattr(context.scene, "pattern_tool", None)
    region, rv3d = context.region, context.region_data
    if not s or not s.show or not rv3d or not context.space_data.overlay.show_overlays:
        return
    shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    ui = context.preferences.system.ui_scale
    labels = []
    gpu.state.blend_set("ALPHA")
    for o in context.visible_objects:
        if not is_outline(o) or len(o.data.edges) > 5000:
            continue
        mw = o.matrix_world
        for num, chains in chains_of(o).items():
            color = (*colorsys.hsv_to_rgb(num * 0.618 % 1, 0.75, 1), 1)
            for chain in chains:
                pts = []
                for a, b in chain:
                    a, b = (location_3d_to_region_2d(region, rv3d, mw @ p) for p in (a, b))
                    if a and b:
                        pts += [a, b]
                if not pts:
                    continue
                batch = batch_for_shader(shader, "LINES", {"pos": [(p.x, p.y, 0) for p in pts]})
                shader.bind()
                shader.uniform_float("viewportSize", (region.width, region.height))
                shader.uniform_float("lineWidth", 4 * ui)
                shader.uniform_float("color", color)
                batch.draw(shader)
                mid = sum(pts, Vector((0, 0))) / len(pts)
                spots = [(a + b) / 2 for a, b in zip(pts[::2], pts[1::2])]
                labels.append((min(spots, key=lambda p: (p - mid).length), str(num), color))
    blf.size(0, 20 * ui)
    blf.enable(0, blf.SHADOW)
    blf.shadow(0, 5, 0, 0, 0, 1)
    for p, text, color in labels:
        blf.color(0, *color)
        blf.position(0, p.x + 8 * ui, p.y + 6 * ui, 0)
        blf.draw(0, text)
    blf.disable(0, blf.SHADOW)
    gpu.state.blend_set("NONE")


CLASSES = (PT_Settings, PT_OT_prepare, PT_OT_mark, PT_OT_create, PT_OT_stitch, PT_PT_panel)
_handle = None


def register():
    global _handle
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.pattern_tool = PointerProperty(type=PT_Settings)
    if not bpy.app.background:
        _handle = bpy.types.SpaceView3D.draw_handler_add(draw_seams, (), "WINDOW", "POST_PIXEL")


def unregister():
    global _handle
    if _handle:
        bpy.types.SpaceView3D.draw_handler_remove(_handle, "WINDOW")
        _handle = None
    del bpy.types.Scene.pattern_tool
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)


if __name__ == "__main__":
    register()

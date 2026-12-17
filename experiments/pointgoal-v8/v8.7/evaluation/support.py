"""Optional cylinder floor pressure diagnostics. No write access to simulation state."""
import warp as wp


@wp.kernel
def accumulate_floor(
    count: wp.array[int],
    pair: wp.array[wp.vec2i],
    world: wp.array[int],
    position: wp.array[wp.vec3],
    address: wp.array2d[int],
    force: wp.array2d[float],
    groups: wp.array[int],
    origin: wp.array2d[wp.vec3],
    rotation: wp.array2d[wp.mat33],
    sizes: wp.array2d[wp.vec3],
    carton: int,
    body: int,
    dt: float,
    sums: wp.array2d[float],
):
    i=wp.tid()
    if i>=count[0]:
        return
    a,b=pair[i][0],pair[i][1]
    if a!=carton and b!=carton:
        return
    other=a
    if a==carton:
        other=b
    w,row=world[i],address[i,0]
    if groups[other]!=8 or row<0 or force[w,row]<=0.001:
        return
    # Cylinder geom_size is (radius, half length, unused). Its axis is
    # body-local Z. Find the horizontal line of action relative to the
    # bottom face centre at this substep, not relative to the start.
    half=sizes[w,carton][1]
    impulse=dt*force[w,row]
    offset=position[i]-origin[w,body]
    wp.atomic_add(sums,w,0,impulse)
    for j in range(2):
        rel=offset[j]+half*rotation[w,body][j,2]
        wp.atomic_add(sums,w,1+j,impulse*rel)


class FloorPressure:
    """Independent check against the existing nine-group normal impulse."""

    def __init__(self,p):
        assert p.kind=='cylinder'
        self.p=p
        self.buffer=wp.zeros((p.n,3),dtype=float)
        self.tensor=wp.to_torch(self.buffer)

    def substep(self):
        p=self.p
        c=p.d.contact
        wp.launch(accumulate_floor,len(c.geom),
                  [p.d.nacon,c.geom,c.worldid,c.pos,c.efc_address,p.d.efc.force,
                   p.armor.groups,p.d.xpos,p.d.xmat,p.m.geom_size,p.geom,p.box,
                   float(p.host.opt.timestep),self.buffer])

"""Read-only Newton foot loads for training and independent evaluation."""

import torch
import warp as wp

from shoumen.timing import PHYSICS_STEPS_PER_CONTROL


@wp.kernel(enable_backward=False)
def _sum_normals(
    count: wp.array[int], first: wp.array[int], second: wp.array[int],
    force: wp.array[wp.spatial_vector], normal: wp.array[wp.vec3],
    shape_body: wp.array[int], ground: wp.array[bool], body_lane: wp.array[int],
    support: wp.array[int], loads: wp.array[float],
):
    i = wp.tid()
    if i >= count[0]:
        return
    a = first[i]
    b = second[i]
    if a < 0 or b < 0:
        return
    body = int(-1)
    if ground[b]:
        body = shape_body[a]
    elif ground[a]:
        body = shape_body[b]
    if body < 0:
        return
    lane = body_lane[body]
    bit = support[body]
    if lane < 0 or (bit != 1 and bit != 2 and bit != 4 and bit != 8):
        return
    foot = int(0)
    if bit == 2:
        foot = 1
    elif bit == 4:
        foot = 2
    elif bit == 8:
        foot = 3
    # A foot may have multiple manifold points. Sum before taking any maximum.
    wp.atomic_add(loads, 4 * lane + foot, wp.abs(wp.dot(wp.spatial_top(force[i]), normal[i])))


class LandingMonitor:
    """Snapshot one complete control before auto-reset. Never write to solver buffers."""

    def __init__(self, num_envs, device, delegate=None):
        self.delegate = delegate
        self.peak_force_n = torch.zeros(num_envs, device=device, dtype=torch.float32)
        self.down_speed_mps = torch.zeros_like(self.peak_force_n)
        self.braking_dv_mps = torch.zeros_like(self.peak_force_n)
        self._incoming = torch.zeros_like(self.peak_force_n)
        self._loads = self.peak_force_n.new_zeros((num_envs, 4))
        self._wp_loads = wp.from_torch(self._loads.view(-1))
        self._samples = None

    def begin_control(self, raw_target, substeps, body):
        if substeps != PHYSICS_STEPS_PER_CONTROL or self._samples not in (None, substeps):
            raise RuntimeError("Soft landing requires ten 500 Hz samples per control")
        self._samples = 0
        self._stream = (wp.stream_from_torch(torch.cuda.current_stream(self._loads.device))
                        if self._loads.is_cuda else None)
        self.peak_force_n.zero_()
        self.braking_dv_mps.zero_()
        data = body.robot.data
        # Include the incoming velocity even if the first solve arrests the fall.
        self.down_speed_mps.copy_((-data.root_com_vel_w.torch[:, 2]).clamp_min_(0))
        self._incoming.copy_(self.down_speed_mps)
        self.weight_n = data.body_mass.torch.sum(dim=1) * 9.81
        if self.delegate is not None:
            self.delegate.begin_control(raw_target, substeps, body)

    def command(self, q_cmd, limited, saturated):
        if self.delegate is not None:
            self.delegate.command(q_cmd, limited, saturated)

    def sample(self, body, contacts):
        c = body.manager.get_contacts()
        self._loads.zero_()
        wp.launch(
            _sum_normals, c.rigid_contact_max,
            inputs=[c.rigid_contact_count, c.rigid_contact_shape0, c.rigid_contact_shape1,
                    c.force, c.rigid_contact_normal, body.model.shape_body, body._ground,
                    body._body_lane, body._support_bit, self._wp_loads],
            device=body.model.device, stream=self._stream,
        )
        torch.maximum(self.peak_force_n, self._loads.amax(1), out=self.peak_force_n)
        # A positional XPBD contact can report a small normal load even when
        # the velocity solve stops the entire descent in one tick. Measure the
        # lost downward speed independently, including the first step after reset.
        down = (-body.robot.data.root_com_vel_w.torch[:, 2]).clamp_min_(0)
        torch.maximum(self.down_speed_mps, down, out=self.down_speed_mps)
        torch.maximum(self.braking_dv_mps, self._incoming - down, out=self.braking_dv_mps)
        self._incoming.copy_(down)
        self._samples += 1
        if self.delegate is not None:
            self.delegate.sample(body, contacts)

    def check_complete(self):
        if self._samples != PHYSICS_STEPS_PER_CONTROL:
            raise RuntimeError("Incomplete Newton landing measurements")

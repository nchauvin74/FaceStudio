"""GNM v4 Head evaluation from the released PCA bases and skinning weights."""

from dataclasses import dataclass

import numpy as np

from .assets import MODELS


@dataclass
class Parameters:
    identity: np.ndarray
    expression: np.ndarray
    rotations: np.ndarray
    translation: np.ndarray

    @classmethod
    def decode(cls, output):
        return cls(
            *(
                output[k][0]
                for k in (
                    "identity.coefficients",
                    "expression.coefficients",
                    "rotations.rotmats",
                    "translation.camera",
                )
            )
        )

    def smooth(self, previous, amount, lock):
        # Project the interpolated matrices back to SO(3). This avoids a
        # discontinuity when the neck rotation crosses +/- pi near frontal.
        r = previous.rotations + amount * (self.rotations - previous.rotations)
        u, _, vt = np.linalg.svd(r)
        u[:, :, -1] *= np.sign(np.linalg.det(u @ vt))[:, None]
        return Parameters(
            previous.identity if lock else previous.identity * 0.96 + self.identity * 0.04,
            previous.expression + amount * (self.expression - previous.expression),
            u @ vt,
            previous.translation + amount * (self.translation - previous.translation),
        )


class ExpressionControl:
    """Scale GNM v4's regional expression weights before skinning the tracked pose."""

    def __init__(self, rest, identity, expression):
        from .lids import margins

        # Derive small linear probes once from the same basis as the head.
        # No extra mesh evaluation or GPU readback while moving the slider.
        lids = margins()[0]

        def gap(v):
            top = v[..., lids[:, 0, 5:10], 1]
            bottom = v[..., lids[:, 1, 6:11], 1]
            return (top - bottom).mean(-1)

        self.gap = gap(rest)
        self.identity_gap = gap(identity)
        self.expression_gap = gap(expression)
        # GNM v4 left/right mouth corners and lower lip center, in metres.
        self.mouth = expression[200:382, [4573, 10701, 12280], :].copy().reshape(182, 9)
        self.travel = np.float32([0.022, 0.022, 0.040])

    def apply(self, pose, gain):
        if gain == 1.0:
            return pose
        gain = max(0.0, min(2.0, gain))
        source = pose.expression
        scaled = source.copy()
        # The final coefficient controls pupil size. Eye rotations also stay live.
        scaled[:382] *= gain
        if gain > 1.0:
            # Only limit additional movement. A full blink on one side must
            # not restrict the opposite brow or the speaker's mouth.
            rest_gap = self.gap + pose.identity @ self.identity_gap
            closing = -(source @ self.expression_gap)
            for i in range(2):
                if closing[i] > 0:
                    limit = max(1.0, 0.85 * rest_gap[i] / closing[i])
                    if limit < gain:
                        region = slice(i * 100, (i + 1) * 100)
                        scaled[region] = source[region] * limit
            movement = (source[200:382] @ self.mouth).reshape(3, 3)
            extent = (np.linalg.norm(movement, axis=1) / self.travel).max()
            if extent * gain > 1.0:
                scaled[200:382] = source[200:382] * max(1.0, 1.0 / extent)
        return Parameters(pose.identity, scaled, pose.rotations, pose.translation)


class Head:
    def __init__(self, device):
        import torch

        self.device = device
        with np.load(MODELS / "gnm_head.npz") as a:

            def tensor(key):
                return torch.from_numpy(a[key]).to(device)

            rest = a["template_vertex_positions"]
            identity = a["vertex_identity_basis"]
            expression = a["expression_basis"]
            self.expression_control = ExpressionControl(rest, identity, expression)
            self.rest = torch.from_numpy(rest).to(device)
            self.joints = tensor("template_joint_positions")
            self.joint_basis = tensor("joint_identity_basis").flatten(1)
            self.parents = a["joint_parent_indices"].tolist()
            self.weights = tensor("skinning_weights").T.contiguous()
            self.faces = tensor("triangles").long()
            self.eye = torch.eye(3, device=device)
            self.basis = torch.cat(
                [
                    torch.from_numpy(identity).to(device).flatten(1),
                    torch.from_numpy(expression).to(device).flatten(1),
                    tensor("pose_correctives_regressor").flatten(1),
                ]
            )
        self.graph = None
        if device == "cuda":
            # The topology and batch size never change. Capture skinning,
            # correctives and normals as a single launch, just like the models.
            self.input = torch.zeros(675, device=device)
            self.stream = torch.cuda.Stream(priority=-1)
            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.stream):
                for _ in range(2):
                    self._surface(self.input)
                self.stream.synchronize()
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=self.stream):
                    self.output = self._surface(self.input)

    @staticmethod
    def _coefficients(p):
        import torch

        coeff = np.concatenate([p.identity, p.expression, p.rotations.ravel(), p.translation])
        return torch.from_numpy(coeff)

    def _positions(self, x):
        import torch

        identity, expression, matrices, translation = x.split([253, 383, 36, 3])
        local = matrices.view(4, 3, 3)
        features = torch.cat([identity, expression, (local - self.eye).flatten()])
        vertices = self.rest + (features @ self.basis).view(-1, 3)
        joints = self.joints + (identity @ self.joint_basis).view(-1, 3)
        world = [local[0]]
        origins = [joints[0] + translation]
        for i, parent in enumerate(self.parents[1:], 1):
            world.append(world[parent] @ local[i])
            origins.append(origins[parent] + world[parent] @ (joints[i] - joints[parent]))
        rotations = torch.stack(world)
        offsets = torch.stack(origins) - (rotations @ joints.unsqueeze(2)).squeeze(2)
        transforms = torch.cat([rotations.flatten(1), offsets], 1)
        skin = self.weights @ transforms
        positions = (skin[:, :9].view(-1, 3, 3) @ vertices.unsqueeze(2)).squeeze(2) + skin[:, 9:]
        return positions

    def __call__(self, p):
        return self._positions(self._coefficients(p).to(self.device)).cpu().numpy()

    def _surface(self, x):
        """Compute area-weighted normals before transferring geometry to Qt."""
        import torch

        v = self._positions(x)
        a, b, c = v[self.faces].unbind(1)
        face_normals = torch.linalg.cross(b - a, c - a)
        normals = torch.zeros_like(v)
        for corner in self.faces.unbind(1):
            normals.index_add_(0, corner, face_normals)
        normals = torch.nn.functional.normalize(normals, dim=1)
        return torch.stack((v, normals))

    def surface(self, p):
        import torch

        x = self._coefficients(p)
        if self.graph is None:
            return self._surface(x).numpy()
        with torch.cuda.stream(self.stream):
            self.input.copy_(x, non_blocking=True)
            self.graph.replay()
            return self.output.cpu().numpy()


def topology():
    with np.load(MODELS / "gnm_head.npz") as data:
        groups = dict(zip(data["vertex_group_names"], data["vertex_groups"]))
        return data["triangles"].astype("u4"), groups, data["template_vertex_positions"]

"""Optional WAM-V16 native integrator. No dependency for Python-only worlds."""

import numpy as np

from irsim.lib.algorithm.vessel_spec import FossenCoeffs


def _check_model(model):
    # Reject changes to the YAML that the fixed-parameter library cannot honor.
    expected = FossenCoeffs(
        m=400,
        T=0.15,
        payload=0,
        X_u=100,
        X_uu=150,
        X_udot=20,
        Y_vdot=0,
        Y_rdot=0,
        N_vdot=0,
        N_rdot=-980,
        Y_vv=-150,
        Y_vr=0,
        Y_rv=0,
        Y_rr=0,
        N_vv=0,
        N_vr=0,
        N_rv=0,
        N_rr=-950,
        I_z=450,
        B=2,
        B_hull=0.5,
        L=5,
        LCG=2.5,
        Y_v=-100,
        N_r=-980,
    )
    hull = model.hull
    stations = {"bow": (2.5, 0), "stern": (-2.5, 0), "port": (0, 1), "stbd": (0, -1)}
    if (
        model.spec.name != "wamv16"
        or model.coeffs != expected
        or (model.twj_min, model.twj_max) != (-500, 1000)
        or any(hull.points.get(k) != v for k, v in stations.items())
        or not np.allclose(
            [hull.A_x, hull.A_y, hull.B, hull.T],
            [0.15, 1.35, 2, 0.15],
            rtol=0,
            atol=1e-14,
        )
    ):
        raise ValueError("backend: native requires the stock 400 kg wamv16 model")


class NativeWamv16:
    """Share one read-only native wave table across vessels within a world."""

    def __init__(self, model):
        _check_model(model)
        try:
            from usv_core import Wamv16
        except (ImportError, OSError, AttributeError) as exc:
            raise ImportError(
                "Install usv-sim-core v1.0.0 for this platform or use backend: python. "
                "https://github.com/CRobot7/usv-sim-core/releases/tag/v1.0.0"
            ) from exc
        if not hasattr(Wamv16, "wrench"):
            raise ImportError("Upgrade usv-sim-core to v1.0.0")
        self.field = None
        self.core = Wamv16()

    def bind(self, field):
        if self.field is field:
            return
        if field is None:
            self.core = type(self.core)()
        else:
            if field.g != 9.81 or field.rho != 1025.0:
                raise ValueError("Native waves require g=9.81 and rho=1025")
            if field.native_core is None:
                table = np.column_stack(
                    [field.zeta_a, field.k, field.omega, field.mu, field.epsilon]
                )
                field.native_core = type(self.core)(table)
            self.core = field.native_core
        self.field = field

"""Optional Fossen 3DOF integrator. Python-only worlds need no native library."""

import numpy as np


class NativeVessel:
    """Keep one parameter snapshot per boat, even on a shared wave field."""

    def __init__(self, model):
        try:
            from usv_core import Vessel
        except (ImportError, OSError, AttributeError) as exc:
            raise ImportError(
                "Install usv-sim-core v1.1.0 or use backend: python. "
                "https://github.com/CRobot7/usv-sim-core/releases/tag/v1.1.0"
            ) from exc
        self.model = model
        self.field = None
        self.coeffs = model.coeffs
        self.core = Vessel.from_irsim(model)

    def bind(self, field):
        if self.field is field and self.coeffs is self.model.coeffs:
            return
        if field is None:
            self.core = type(self.core).from_irsim(self.model)
        else:
            table = np.column_stack(
                [field.zeta_a, field.k, field.omega, field.mu, field.epsilon]
            )
            self.core = type(self.core).from_irsim(
                self.model, table, wave_rho=field.rho, gravity=field.g
            )
            # Elevation is independent of hull geometry. Never share forces.
            if field.native_core is None:
                field.native_core = self.core
        self.coeffs = self.model.coeffs
        self.field = field

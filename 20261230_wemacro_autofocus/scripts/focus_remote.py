"""autofocus.py for rig_server.py: one program at a time on the rig, and STOP halts the rail at once.

autofocus.py itself stays as focus.sh uses it on the Mac. Run by: rig.py autofocus
"""

import asyncio

import autofocus as af
import stage as xy
from tile_run import halt_rail


class HaltingRail(af.Rail):
    async def move_to(self, target, settle=0.3):
        try:
            await super().move_to(target, settle)
        except asyncio.CancelledError:
            await halt_rail(self)  # now, not only after live view was switched off
            raise


if __name__ == "__main__":
    af.Rail = HaltingRail
    xy.take_lock()
    xy.run_command(af.main)

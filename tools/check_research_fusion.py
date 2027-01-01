"""Check native research fusion with synthetic observations and no devices."""
import argparse
import asyncio
import math
from pathlib import Path

from holosync.research_fusion import ResearchFusion


async def check(platform=None):
    cameras = [{"sensor_id": f"cam{i}", "serial": str(100 + i)} for i in range(3)]
    solver = ResearchFusion(dict(cameras=cameras, research_platform_path=platform))
    views = {camera["sensor_id"]: dict(position=[x, .2, .03], quality=.91,
                                        observed_at_s=1., received_at_s=1.02)
             for camera, x in zip(cameras, (.100, .102, .900))}
    result = (await solver.solve(40, [dict(name="object", views=views)])).get("object")
    if (not result or result["sensors"] != ["cam0", "cam1"]
            or not math.isclose(result["position"][0], .101, abs_tol=1e-5)):
        raise RuntimeError(f"Consensus check failed. Got {result}")
    print(f"Research fusion OK. cam0 and cam1 support x = {result['position'][0]:.3f} m.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research-platform-path", type=Path, help="Path to a data_fusion checkout")
    try:
        asyncio.run(check(parser.parse_args().research_platform_path))
    except (OSError, RuntimeError, ImportError) as exc:
        parser.exit(1, f"Research fusion unavailable. {exc}\n")

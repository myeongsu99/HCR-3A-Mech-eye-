"""Read-only check: camera info + temperature trend. No capture, no settings change."""
import time
from mecheye.area_scan_3d_camera import Camera, CameraInfo, CameraStatus
from mecheye.area_scan_3d_camera_utils import print_camera_info

infos = Camera.discover_cameras()
print(f"found {len(infos)} camera(s)")
for info in infos:
    print_camera_info(info)
if not infos:
    raise SystemExit(1)

camera = Camera()
err = camera.connect(infos[0])
if not err.is_ok():
    print("connect failed:", err.error_code, err.error_description)
    raise SystemExit(1)

for i in range(2):
    status = CameraStatus()
    camera.get_camera_status(status)
    t = status.temperature
    print(time.strftime("%H:%M:%S"), f"CPU {t.cpu_temperature:.1f}C  projector {t.projector_temperature:.1f}C")
    if i == 0:
        time.sleep(30)
camera.disconnect()

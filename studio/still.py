"""Windows photo helper. Keep the camera driver and its timeout outside Qt and CUDA."""

import asyncio
import gc
import struct
import sys


def select_device(devices, path, name):
    # DirectShow and Media Foundation can give the same USB device different
    # interface class suffixes. Never substitute a different connected camera.
    if path:
        key = path.casefold().split("#{")[0]
        matches = [d for d in devices if d.id.casefold().split("#{")[0] == key]
    else:
        matches = [d for d in devices if d.name == name]
    if len(matches) != 1:
        raise RuntimeError(
            "Could not identify the selected camera. Reconnect it and restart Face Studio."
        )
    return matches[0]


def best_format(formats):
    def rank(p):
        rate = getattr(p, "frame_rate", None)
        fps = rate.numerator / max(rate.denominator, 1) if rate else 0
        return p.width * p.height, p.type == "Image", fps

    valid = [p for p in formats if p.width and p.height]
    if not valid:
        raise RuntimeError("The camera did not advertise a Windows photo format.")
    return max(valid, key=rank)


async def photograph(path, name):
    from winrt.windows.devices.enumeration import DeviceClass, DeviceInformation
    from winrt.windows.media.capture import (
        MediaCapture,
        MediaCaptureInitializationSettings,
        MediaStreamType,
        PhotoCaptureSource,
        StreamingCaptureMode,
    )
    from winrt.windows.media.mediaproperties import (
        ImageEncodingProperties,
        VideoEncodingProperties,
    )
    from winrt.windows.storage.streams import (
        Buffer,
        InMemoryRandomAccessStream,
        InputStreamOptions,
    )

    devices = await DeviceInformation.find_all_async(DeviceClass.VIDEO_CAPTURE)
    device = select_device(devices, path, name)
    settings = MediaCaptureInitializationSettings()
    settings.streaming_capture_mode = StreamingCaptureMode.VIDEO
    settings.video_device_id = device.id
    # AUTO selects the dedicated photo pin if present. MX Brio shares one pin.
    settings.photo_capture_source = PhotoCaptureSource.AUTO
    camera = MediaCapture()
    stream = InMemoryRandomAccessStream()
    try:
        await camera.initialize_async(settings)
        control = camera.video_device_controller
        mode = MediaStreamType.PHOTO
        formats = control.get_available_media_stream_properties(mode)
        best = best_format(
            p.as_(VideoEncodingProperties if p.type == "Video" else ImageEncodingProperties)
            for p in formats
            if p.type in ("Image", "Video")
        )
        await control.set_media_stream_properties_async(mode, best)
        # Uncompressed output avoids introducing an additional JPEG encode.
        await camera.capture_photo_to_stream_async(ImageEncodingProperties.create_bmp(), stream)
        stream.seek(0)
        buf = await stream.read_async(Buffer(stream.size), stream.size, InputStreamOptions.NONE)
        return best.width, best.height, bytes(buf)
    finally:
        stream.close()
        camera.close()


def main(path, name):
    from winrt import runtime

    runtime.init_apartment(runtime.MTA)
    try:
        w, h, image = asyncio.run(photograph(path, name))
    finally:
        gc.collect()
        runtime.uninit_apartment()
    sys.stdout.buffer.write(struct.pack("<II", w, h))
    sys.stdout.buffer.write(image)


if __name__ == "__main__":
    try:
        main(*sys.argv[1:])
    except ImportError:
        sys.exit("Run Setup.cmd to install the Windows photo components.")
    except (OSError, RuntimeError, ValueError) as error:
        sys.exit(str(error) or "The camera could not capture a photo.")

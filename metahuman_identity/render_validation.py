"""Check actual head-hair pixel contribution; no third-party image libraries."""
import struct
import zlib


def read_rgba_png(path):
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise RuntimeError("Invalid render PNG: " + str(path))
    width, height, depth, color, compression, filtering, interlace = struct.unpack(
        ">IIBBBBB", data[16:29])
    if (depth, color, compression, filtering, interlace) != (8, 6, 0, 0, 0):
        raise RuntimeError("Expected a non-interlaced RGBA8 render")
    compressed, offset = bytearray(), 8
    while offset < len(data):
        if offset + 12 > len(data):
            raise RuntimeError("Incomplete PNG chunk")
        size = struct.unpack(">I", data[offset:offset + 4])[0]
        if offset + size + 12 > len(data):
            raise RuntimeError("Incomplete PNG payload")
        if data[offset + 4:offset + 8] == b"IDAT":
            compressed.extend(data[offset + 8:offset + 8 + size])
        if data[offset + 4:offset + 8] == b"IEND":
            break
        offset += size + 12
    raw = zlib.decompress(compressed)
    stride = width * 4
    previous = bytearray(stride)
    pixels = bytearray()
    for y in range(height):
        offset = y * (stride + 1)
        mode, row = raw[offset], bytearray(raw[offset + 1:offset + 1 + stride])
        if mode > 4:
            raise RuntimeError("Unsupported PNG filter")
        if mode:
            for x in range(stride):
                left = row[x - 4] if x >= 4 else 0
                above, upper_left = previous[x], previous[x - 4] if x >= 4 else 0
                if mode == 1:
                    prediction = left
                elif mode == 2:
                    prediction = above
                elif mode == 3:
                    prediction = (left + above) // 2
                else:
                    estimate = left + above - upper_left
                    errors = (abs(estimate - left), abs(estimate - above), abs(estimate - upper_left))
                    prediction = (left, above, upper_left)[errors.index(min(errors))]
                row[x] = (row[x] + prediction) & 255
        pixels.extend(row)
        previous = row
    return width, height, pixels


def verify_hair_contribution(with_hair, without_hair, expected_hair=True):
    width, height, visible = read_rgba_png(with_hair)
    other_width, other_height, hidden = read_rgba_png(without_hair)
    if (width, height) != (other_width, other_height):
        raise RuntimeError("Hair probe dimensions differ")
    # Ignore alpha and small temporal/AA noise. The top 80% contains the head
    # in our fixed face camera and avoids clothing variation at the bottom.
    changed = 0
    for offset in range(0, width * int(height * 0.8) * 4, 4):
        if max(abs(visible[offset + channel] - hidden[offset + channel]) for channel in range(3)) >= 16:
            changed += 1
    minimum = max(256, width * height // 1024)
    result = {"method": "SceneCapture head Hair visible/hidden pixel difference",
              "changed_pixels": changed, "minimum_changed_pixels": minimum,
              "channel_delta_threshold_8bit": 16, "checked_top_fraction": 0.8,
              "expected_hair": expected_hair,
              "passed": (changed >= minimum) if expected_hair else (changed < minimum)}
    if not result["passed"]:
        raise RuntimeError(f"Head Hair pixel check failed: changed={changed}, expected_hair={expected_hair}")
    return result

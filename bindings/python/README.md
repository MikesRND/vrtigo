# VRTigo Python Bindings

Python bindings for [VRTigo](https://github.com/MikesRND/vrtigo), a header-only
C++20 library for building and parsing VITA 49.2 VRT (VITA Radio Transport)
packets. The bindings are built with nanobind and ship with type stubs.

VRTigo is experimental and pre-1.0, so the API may change between minor versions.

## Installation

```bash
pip install vrtigo
```

Prebuilt wheels are published for Linux (x86_64 and aarch64) on Python 3.11,
3.12 and 3.13. NumPy 2.0 or newer is required.

## What's Included

- `DataPacket` and `ContextPacket`: owning packet objects that are safe to retain.
- `DataPacketView` and `ContextPacketView`: non-owning views created with
  `parse(bytes)`. `DataPacketView` also provides zero-copy payload access
  through `payload_view`.
- `VRTFileReader` and `UDPVRTReader`: read packets from files and UDP sockets.
- `SampleFramer`: accumulates packet payloads into fixed-size sample frames.
- `Timestamp`, `Duration`, `SamplePeriod`, `SampleClock` and `StartTime`:
  picosecond-accurate VRT time and scheduling helpers.

## Documentation

- [Python bindings overview](https://github.com/MikesRND/vrtigo/blob/main/docs/python-bindings.md)
- [Documentation index](https://github.com/MikesRND/vrtigo/blob/main/docs/README.md)
- [Changelog](https://github.com/MikesRND/vrtigo/blob/main/CHANGELOG.md)

## Development

To build and test the bindings from a repository checkout, see
[DEVELOPMENT.md](https://github.com/MikesRND/vrtigo/blob/main/DEVELOPMENT.md).

## License

MIT. See [LICENSE](https://github.com/MikesRND/vrtigo/blob/main/LICENSE).

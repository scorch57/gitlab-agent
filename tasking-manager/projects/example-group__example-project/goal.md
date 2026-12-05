# Example: Diffie-Hellman groups library

Provide every MODP group from RFC 3526 and every FFDHE group from RFC 7919 as named, validated
parameters, with a small API to look a group up by name.

Acceptance criteria:
- Each group's prime and generator match the RFC exactly, with a test per group.
- `get_group(name)` returns the parameters; unknown names raise a clear error.
- The README lists the supported groups.

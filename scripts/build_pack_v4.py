import sys

from v4_patch import patched_source

code = patched_source()
exec(compile(code, 'build_pack_v4_patched', 'exec'), {'__name__': '__main__'})

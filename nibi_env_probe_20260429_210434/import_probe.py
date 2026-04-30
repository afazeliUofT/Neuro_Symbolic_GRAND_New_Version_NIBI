import importlib
import os
import platform
import site
import sys

print("executable:", sys.executable)
print("python:", sys.version.replace("\n", " "))
print("platform:", platform.platform())
print("prefix:", sys.prefix)
print("base_prefix:", getattr(sys, "base_prefix", ""))

try:
    print("sitepackages:", site.getsitepackages())
except Exception as e:
    print("sitepackages_error:", repr(e))

print("PYTHONPATH:", os.environ.get("PYTHONPATH"))
print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
print("LD_LIBRARY_PATH:", os.environ.get("LD_LIBRARY_PATH"))

mods = ["numpy", "scipy", "yaml", "tensorflow", "sionna"]
for m in mods:
    try:
        mod = importlib.import_module(m)
        print(f"{m}: OK version={getattr(mod, '__version__', 'imported')} file={getattr(mod, '__file__', None)}")
    except Exception as e:
        print(f"{m}: ERROR {type(e).__name__}: {e}")

try:
    import tensorflow as tf
    print("tf_physical_devices:", tf.config.list_physical_devices())
    print("tf_gpus:", tf.config.list_physical_devices("GPU"))
    try:
        print("tf_build_info:", tf.sysconfig.get_build_info())
    except Exception as e:
        print("tf_build_info_error:", repr(e))
except Exception as e:
    print("tensorflow_deep_probe_error:", type(e).__name__, e)

try:
    from sionna.phy.fec.ldpc import LDPC5GEncoder, LDPC5GDecoder
    print("sionna_ldpc_import: OK", LDPC5GEncoder, LDPC5GDecoder)
except Exception as e:
    print("sionna_ldpc_import: ERROR", type(e).__name__, e)

try:
    from sionna.phy.ofdm import ResourceGrid
    from sionna.phy.channel import OFDMChannel
    from sionna.phy.channel.tr38901 import CDL, AntennaArray
    print("sionna_cdl_imports: OK", ResourceGrid, OFDMChannel, CDL, AntennaArray)
except Exception as e:
    print("sionna_cdl_imports: ERROR", type(e).__name__, e)

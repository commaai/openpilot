import os
import fastcapnp as capnp
import opendbc

capnp.remove_import_hook()

# not with importlib.resources: it imports 100 modules, and every process pays for that
CEREAL_PATH = os.path.dirname(os.path.abspath(__file__))
opendbc_import_path = os.path.join(os.path.dirname(os.path.realpath(opendbc.__file__)), 'car')
log = capnp.load(os.path.join(CEREAL_PATH, "log.capnp"), imports=[opendbc_import_path])
custom = capnp.load(os.path.join(CEREAL_PATH, "custom.capnp"), imports=[opendbc_import_path])

from dataclasses import dataclass, field
from enum import IntFlag, StrEnum

from opendbc.car.structs import CarParams
from opendbc.car import Bus, CarSpecs, DbcDict, PlatformConfig, Platforms
from opendbc.car.lateral import AngleSteeringLimitsVM
from opendbc.car.docs_definitions import CarDocs, CarHarness, CarParts
from opendbc.car.fw_query_definitions import FwQueryConfig, Request, p16, uds
from opendbc.car.vin import Vin

Ecu = CarParams.Ecu


class CarControllerParams:
  STEER_STEP = 5  # 20 Hz

  ANGLE_LIMITS: AngleSteeringLimitsVM = AngleSteeringLimitsVM(
    390, # deg
    MAX_LATERAL_ACCEL=3.0,  # m/s^2
    MAX_ANGLE_RATE=12.5,  # deg/frame, 250°/s
  )
  STEER_DRIVER_ALLOWANCE = 0.5  # Driver intervention threshold, Nm


class PSASafetyFlags(IntFlag):
  ANGLE_CAM_BUS = 1


class WMI(StrEnum):
  PEUGEOT = "VR3"
  OPEL = "VXK"


@dataclass
class PSACarDocs(CarDocs):
  package: str = "Adaptive Cruise Control (ACC) & Lane Assist"
  car_parts: CarParts = field(default_factory=CarParts.common([CarHarness.psa_a]))


@dataclass
class PSAPlatformConfig(PlatformConfig):
  dbc_dict: DbcDict = field(default_factory=lambda: {
    Bus.pt: 'psa_aee2010_r3',
  })
  wmis: set[WMI] = field(default_factory=set)
  lines: set[str] = field(default_factory=set)
  years: set[str] = field(default_factory=set)


class CAR(Platforms):
  config: PSAPlatformConfig

  PSA_PEUGEOT_208 = PSAPlatformConfig(
    [PSACarDocs("Peugeot 208 2019-25")],
    CarSpecs(wheelbase=2.54, steerRatio=17.6),
    wmis={WMI.PEUGEOT, WMI.OPEL},
    lines={"U"},  # 208, 2008, Corsa, Mokka
  )
  PSA_PEUGEOT_508 = PSAPlatformConfig(
    [PSACarDocs("Peugeot 508 2018-20")],
    CarSpecs(wheelbase=2.79, steerRatio=17.6),
    wmis={WMI.PEUGEOT},
    lines={"F"},
    years={"J", "K", "L"},  # 2018-20 only, a newer VR3F VIN can also be a 308 or 408
  )


def match_fw_to_car_fuzzy(live_fw_versions, vin, offline_fw_versions) -> set[str]:
  # the ABS only returns a serial number, so match on the VIN
  vin_obj = Vin(vin)
  line = vin_obj.vds[:1]
  year = vin_obj.vis[:1]

  candidates = set()
  for platform in CAR:
    if vin_obj.wmi in platform.config.wmis and line in platform.config.lines and (not platform.config.years or year in platform.config.years):
      candidates.add(platform)

  return {str(c) for c in candidates}


PSA_DIAG_REQUEST = bytes([uds.SERVICE_TYPE.DIAGNOSTIC_SESSION_CONTROL, uds.SESSION_TYPE.DEFAULT])
PSA_DIAG_RESPONSE = bytes([uds.SERVICE_TYPE.DIAGNOSTIC_SESSION_CONTROL + 0x40, uds.SESSION_TYPE.DEFAULT])
PSA_SERIAL_REQUEST = bytes([uds.SERVICE_TYPE.READ_DATA_BY_IDENTIFIER]) + p16(uds.DATA_IDENTIFIER_TYPE.ECU_SERIAL_NUMBER)
PSA_SERIAL_RESPONSE = bytes([uds.SERVICE_TYPE.READ_DATA_BY_IDENTIFIER + 0x40]) + p16(uds.DATA_IDENTIFIER_TYPE.ECU_SERIAL_NUMBER)

FW_QUERY_CONFIG = FwQueryConfig(
  fw_version_regex=br"\d{18}[0-9A-Z]?",
  requests=[
    Request(
      [PSA_DIAG_REQUEST, PSA_SERIAL_REQUEST],
      [PSA_DIAG_RESPONSE, PSA_SERIAL_RESPONSE],
      rx_offset=-0x20,
      bus=0,
      obd_multiplexing=False,
    ),
  ],
  match_fw_to_car_fuzzy=match_fw_to_car_fuzzy,
)

DBC = CAR.create_dbc_map()

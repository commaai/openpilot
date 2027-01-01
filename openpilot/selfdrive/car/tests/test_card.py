from opendbc.car.car_helpers import interfaces
from opendbc.car.toyota.values import CAR
from openpilot.common.params import Params
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.car.card import Car


class TestCard(OpenpilotTestCase):
  def test_secoc_key_not_hex(self):
    Params().put("SecOCKey", "0123456789abcdef0123456789abcdeg", block=True)

    CarInterface = interfaces[CAR.TOYOTA_RAV4_PRIME]
    CP = CarInterface.get_non_essential_params(CAR.TOYOTA_RAV4_PRIME)
    card = Car(CI=CarInterface(CP), RI=CarInterface.RadarInterface(CP))
    assert not card.CP.secOcKeyAvailable

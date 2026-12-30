from openpilot.common.esim.base import LPABase, Profile
from openpilot.common.esim.esim import resolve_iccid
from openpilot.common.test import OpenpilotTestCase


class TestResolveIccid(OpenpilotTestCase):
  def test_index_or_iccid(self, mocker):
    lpa = mocker.MagicMock(spec=LPABase)
    lpa.list_profiles.return_value = [
      Profile('89852351224030086192', 'comma.ai', True, 'Webbing'),
      Profile('8910000000000000017', 'new', False, 'Connect'),
    ]

    # 1-based index into the list sorted by iccid, as printed by `list`
    assert resolve_iccid(lpa, '1') == '8910000000000000017'
    assert resolve_iccid(lpa, '2') == '89852351224030086192'

    assert resolve_iccid(lpa, '89852351224030086192') == '89852351224030086192'
    assert resolve_iccid(lpa, '8910000000000000017') == '8910000000000000017'
    # an iccid that isn't installed is still rejected
    with self.assertRaises(SystemExit):
      resolve_iccid(lpa, '89000000000000000001')

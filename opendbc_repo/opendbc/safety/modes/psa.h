#ifndef SAFETY_MODES_PSA_H
#define SAFETY_MODES_PSA_H

#include "opendbc/safety/declarations.h"

#define PSA_STEERING              757U  // RX from XXX, driver torque
#define PSA_STEERING_ALT          773U  // RX from EPS, steering angle
#define PSA_HS2_DYN_ABR_38D       909U  // RX from UC_FREIN, speed
#define PSA_HS2_DAT_MDD_CMD_452   1106U  // RX from BSI, cruise state
#define PSA_DAT_BSI               1042U  // RX from BSI, brake
#define PSA_DRIVER                1390U  // RX from XXX, gas pedal
#define PSA_LANE_KEEP_ASSIST      1010U  // TX from OP,  EPS

// CAN bus
#define PSA_MAIN_BUS 0U
#define PSA_ADAS_BUS 1U
#define PSA_CAM_BUS  2U

#define PSA_RX_CHECKS(angle_bus) \
  {.msg = {{PSA_HS2_DAT_MDD_CMD_452, PSA_ADAS_BUS, 6, 20U, .max_counter = 15U, .ignore_quality_flag = true}, { 0 }, { 0 }}},  /* cruise state */ \
  {.msg = {{PSA_HS2_DYN_ABR_38D, PSA_MAIN_BUS, 8, 25U, .max_counter = 15U}, { 0 }, { 0 }}},  /* speed */ \
  {.msg = {{PSA_STEERING_ALT, (angle_bus), 7, 100U, .ignore_checksum = true, .ignore_counter = true, .ignore_quality_flag = true}, { 0 }, { 0 }}},  /* steering angle */ \
  {.msg = {{PSA_STEERING, PSA_MAIN_BUS, 7, 100U, .ignore_checksum = true, .ignore_counter = true, .ignore_quality_flag = true}, { 0 }, { 0 }}},  /* driver torque */ \
  {.msg = {{PSA_DRIVER, PSA_CAM_BUS, 6, 10U, .ignore_checksum = true, .ignore_counter = true, .ignore_quality_flag = true},  /* gas pedal, length varies by car */ \
           {PSA_DRIVER, PSA_CAM_BUS, 7, 10U, .ignore_checksum = true, .ignore_counter = true, .ignore_quality_flag = true}, { 0 }}}, \
  {.msg = {{PSA_DAT_BSI, PSA_CAM_BUS, 8, 20U, .ignore_checksum = true, .ignore_counter = true, .ignore_quality_flag = true}, { 0 }, { 0 }}},  /* brake */

static uint8_t psa_get_counter(const CANPacket_t *msg) {
  uint8_t cnt = 0;
  if (msg->addr == PSA_HS2_DAT_MDD_CMD_452) {
    cnt = (msg->data[3] >> 4) & 0xFU;
  }
  if (msg->addr == PSA_HS2_DYN_ABR_38D) {
    cnt = (msg->data[5] >> 4) & 0xFU;
  }
  return cnt;
}

static uint32_t psa_get_checksum(const CANPacket_t *msg) {
  return GET_BYTES_BE(msg, 5, 1) & 0xFU;
}

static uint8_t psa_checksum(const CANPacket_t *msg, uint8_t chk_ini, uint32_t chk_pos) {
  uint32_t len = GET_LEN(msg);

  uint8_t sum = 0;
  for (uint32_t i = 0U; i < len; i++) {
    uint8_t b = msg->data[i];

    if (i == chk_pos) {
      // set checksum in low nibble to 0
      b &= 0xF0U;
    }
    sum += (b >> 4) + (b & 0xFU);
  }
  return (chk_ini - sum) & 0xFU;
}

static uint32_t psa_compute_checksum(const CANPacket_t *msg) {
  uint8_t chk = 0;
  if (msg->addr == PSA_HS2_DAT_MDD_CMD_452) {
    chk = psa_checksum(msg, 0x4, 5U);
  }
  if (msg->addr == PSA_HS2_DYN_ABR_38D) {
    chk = psa_checksum(msg, 0x7, 5U);
  }
  return chk;
}

static bool psa_get_quality_flag_valid(const CANPacket_t *msg) {
  // Only PSA_HS2_DYN_ABR_38D has quality flag checks enabled.
  return GET_BYTES_BE(msg, 0, 2) != 0xFFFFU;  // VITESSE_VEHICULE_ROUES != Invalid
}

static void psa_rx_hook(const CANPacket_t *msg) {
  if (msg->addr == PSA_STEERING_ALT) {
    int angle_meas_new = to_signed(GET_BYTES_BE(msg, 0, 2), 16);  // ANGLE
    update_sample(&safety.angle_meas, angle_meas_new);
  }
  if (msg_matches(msg, PSA_HS2_DYN_ABR_38D, PSA_MAIN_BUS)) {
    uint32_t speed = GET_BYTES_BE(msg, 0, 2);
    safety.vehicle_moving = speed > 0U;
    UPDATE_VEHICLE_SPEED((float)speed * 0.01f * KPH_TO_MS);  // VITESSE_VEHICULE_ROUES
  }

  if (msg_matches(msg, PSA_HS2_DAT_MDD_CMD_452, PSA_ADAS_BUS)) {
    pcm_cruise_check(GET_BIT(msg, 23U));  // RVV_ACC_ACTIVATION_REQ
  }

  if (msg_matches(msg, PSA_DAT_BSI, PSA_CAM_BUS)) {
    safety.brake_pressed = GET_BIT(msg, 5U);  // P013_MainBrake
  }
  if (msg_matches(msg, PSA_DRIVER, PSA_CAM_BUS)) {
    safety.gas_pressed = msg->data[3] > 0U;  // GAS_PEDAL
  }
}

static bool psa_tx_hook(const CANPacket_t *msg) {
  static const AngleSteeringLimits PSA_STEERING_LIMITS = {
    .max_angle = 3900,
    .angle_deg_to_can = 10.0f,
    .frequency = 20U,
  };

  // NOTE: based off PSA_PEUGEOT_208 to match openpilot
  static const AngleSteeringParams PSA_STEERING_PARAMS = {
    .slip_factor = -0.0006603473577153204f,  // calc_slip_factor(VM)
    .steer_ratio = 17.6f,
    .wheelbase = 2.54f,
  };

  // The TX list dispatches only PSA_LANE_KEEP_ASSIST on PSA_MAIN_BUS to this hook.
  // SET_ANGLE
  int desired_angle = to_signed(GET_BYTES_BE(msg, 6, 2) >> 2, 14);
  // TORQUE_FACTOR
  bool lka_active = (msg->data[5] >> 1) != 0U;

  return !steer_angle_cmd_checks_vm(desired_angle, lka_active, PSA_STEERING_LIMITS, PSA_STEERING_PARAMS);
}

static safety_config psa_init(uint16_t param) {
  // some cars only have the steering angle on the camera bus
  const uint16_t PSA_PARAM_ANGLE_CAM_BUS = 1U;

  static const CanMsg PSA_TX_MSGS[] = {
    {PSA_LANE_KEEP_ASSIST, PSA_MAIN_BUS, 8, .check_relay = true},  // EPS steering
  };

  static const RxCheck psa_rx_checks[] = {
    PSA_RX_CHECKS(PSA_MAIN_BUS)
  };

  static const RxCheck psa_angle_cam_rx_checks[] = {
    PSA_RX_CHECKS(PSA_CAM_BUS)
  };

  return GET_FLAG(param, PSA_PARAM_ANGLE_CAM_BUS) ? BUILD_SAFETY_CFG(psa_angle_cam_rx_checks, PSA_TX_MSGS) : BUILD_SAFETY_CFG(psa_rx_checks, PSA_TX_MSGS);
}

const safety_hooks psa_hooks = {
  .init = psa_init,
  .rx = psa_rx_hook,
  .tx = psa_tx_hook,
  .get_counter = psa_get_counter,
  .get_checksum = psa_get_checksum,
  .compute_checksum = psa_compute_checksum,
  .get_quality_flag_valid = psa_get_quality_flag_valid,
};

#endif  // SAFETY_MODES_PSA_H

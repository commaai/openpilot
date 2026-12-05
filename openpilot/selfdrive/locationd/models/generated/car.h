#pragma once
#include "rednose/helpers/ekf.h"
extern "C" {
void car_update_25(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void car_update_24(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void car_update_30(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void car_update_26(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void car_update_27(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void car_update_29(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void car_update_28(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void car_update_31(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void car_err_fun(double *nom_x, double *delta_x, double *out_5017449496784240288);
void car_inv_err_fun(double *nom_x, double *true_x, double *out_2451179034652824791);
void car_H_mod_fun(double *state, double *out_5296291963477397402);
void car_f_fun(double *state, double dt, double *out_6706873069871642970);
void car_F_fun(double *state, double dt, double *out_5612720312537229209);
void car_h_25(double *state, double *unused, double *out_707189013948925693);
void car_H_25(double *state, double *unused, double *out_5229114077258294409);
void car_h_24(double *state, double *unused, double *out_5547803032829240038);
void car_H_24(double *state, double *unused, double *out_7401763676263793975);
void car_h_30(double *state, double *unused, double *out_550002345597796548);
void car_H_30(double *state, double *unused, double *out_2710781118751045782);
void car_h_26(double *state, double *unused, double *out_1493512198499458983);
void car_H_26(double *state, double *unused, double *out_8970617396132350633);
void car_h_27(double *state, double *unused, double *out_6727954420479775120);
void car_H_27(double *state, double *unused, double *out_487187047567102565);
void car_h_29(double *state, double *unused, double *out_6452760358195269231);
void car_H_29(double *state, double *unused, double *out_2200549774436653598);
void car_h_28(double *state, double *unused, double *out_7814681068836239447);
void car_H_28(double *state, double *unused, double *out_7282948791506184172);
void car_h_31(double *state, double *unused, double *out_8167747778197814018);
void car_H_31(double *state, double *unused, double *out_8849918575343849507);
void car_predict(double *in_x, double *in_P, double *in_Q, double dt);
void car_set_rotational_inertia(double x);
void car_set_center_to_front(double x);
void car_set_center_to_rear(double x);
void car_set_stiffness_front(double x);
void car_set_stiffness_rear(double x);
}
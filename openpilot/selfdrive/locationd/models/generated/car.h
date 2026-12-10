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
void car_err_fun(double *nom_x, double *delta_x, double *out_2756210142551080538);
void car_inv_err_fun(double *nom_x, double *true_x, double *out_2967808857653233410);
void car_H_mod_fun(double *state, double *out_2769009331780467925);
void car_f_fun(double *state, double dt, double *out_2361245923010910943);
void car_F_fun(double *state, double dt, double *out_2082951966330113470);
void car_h_25(double *state, double *unused, double *out_4981784325141681325);
void car_H_25(double *state, double *unused, double *out_2134682493404196915);
void car_h_24(double *state, double *unused, double *out_6112547755255962303);
void car_H_24(double *state, double *unused, double *out_4311896917011346888);
void car_h_30(double *state, double *unused, double *out_4825082271849328407);
void car_H_30(double *state, double *unused, double *out_2393013836723411283);
void car_h_26(double *state, double *unused, double *out_3763080409955513001);
void car_H_26(double *state, double *unused, double *out_1606820825469859309);
void car_h_27(double *state, double *unused, double *out_7065918231154021145);
void car_H_27(double *state, double *unused, double *out_4567777148523836194);
void car_h_29(double *state, double *unused, double *out_6305010376423675367);
void car_H_29(double *state, double *unused, double *out_1882782492409019099);
void car_h_28(double *state, double *unused, double *out_3649644941504951129);
void car_H_28(double *state, double *unused, double *out_80847779156307152);
void car_h_31(double *state, double *unused, double *out_1789050901208669611);
void car_H_31(double *state, double *unused, double *out_2233028927703210785);
void car_predict(double *in_x, double *in_P, double *in_Q, double dt);
void car_set_rotational_inertia(double x);
void car_set_center_to_front(double x);
void car_set_center_to_rear(double x);
void car_set_stiffness_front(double x);
void car_set_stiffness_rear(double x);
}
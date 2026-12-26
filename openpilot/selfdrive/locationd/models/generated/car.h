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
void car_err_fun(double *nom_x, double *delta_x, double *out_8971492660203290650);
void car_inv_err_fun(double *nom_x, double *true_x, double *out_7051130545439544805);
void car_H_mod_fun(double *state, double *out_4598444335371124253);
void car_f_fun(double *state, double dt, double *out_2250419102093565240);
void car_F_fun(double *state, double dt, double *out_1187000361679633057);
void car_h_25(double *state, double *unused, double *out_782952625296280019);
void car_H_25(double *state, double *unused, double *out_305247489813540587);
void car_h_24(double *state, double *unused, double *out_1004359505732244610);
void car_H_24(double *state, double *unused, double *out_2482461913420690560);
void car_h_30(double *state, double *unused, double *out_5035790184059993176);
void car_H_30(double *state, double *unused, double *out_2823580448320789214);
void car_h_26(double *state, double *unused, double *out_4092280331158330741);
void car_H_26(double *state, double *unused, double *out_3609773459574341188);
void car_h_27(double *state, double *unused, double *out_179636740619802502);
void car_H_27(double *state, double *unused, double *out_5047174519504732431);
void car_h_29(double *state, double *unused, double *out_2768089249735682459);
void car_H_29(double *state, double *unused, double *out_3333811792635181398);
void car_h_28(double *state, double *unused, double *out_4822036527041043143);
void car_H_28(double *state, double *unused, double *out_1748587224434349176);
void car_h_31(double *state, double *unused, double *out_4420402153550302369);
void car_H_31(double *state, double *unused, double *out_2983565357340989712);
void car_predict(double *in_x, double *in_P, double *in_Q, double dt);
void car_set_rotational_inertia(double x);
void car_set_center_to_front(double x);
void car_set_center_to_rear(double x);
void car_set_stiffness_front(double x);
void car_set_stiffness_rear(double x);
}
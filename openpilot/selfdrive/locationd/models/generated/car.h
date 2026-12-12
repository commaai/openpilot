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
void car_err_fun(double *nom_x, double *delta_x, double *out_7978618377738308997);
void car_inv_err_fun(double *nom_x, double *true_x, double *out_362826506034361095);
void car_H_mod_fun(double *state, double *out_4178911389518317557);
void car_f_fun(double *state, double dt, double *out_6134425896418383353);
void car_F_fun(double *state, double dt, double *out_5332552276176153941);
void car_h_25(double *state, double *unused, double *out_2537298113400958063);
void car_H_25(double *state, double *unused, double *out_655862750872952409);
void car_h_24(double *state, double *unused, double *out_8939941029962228488);
void car_H_24(double *state, double *unused, double *out_2833077174480102382);
void car_h_30(double *state, double *unused, double *out_1957253614532666850);
void car_H_30(double *state, double *unused, double *out_3174195709380201036);
void car_h_26(double *state, double *unused, double *out_4994039665976999535);
void car_H_26(double *state, double *unused, double *out_3085640568001103815);
void car_h_27(double *state, double *unused, double *out_1933982228724480546);
void car_H_27(double *state, double *unused, double *out_5397789780564144253);
void car_h_29(double *state, double *unused, double *out_1013743761631004415);
void car_H_29(double *state, double *unused, double *out_3684427053694593220);
void car_h_28(double *state, double *unused, double *out_4970768280168813231);
void car_H_28(double *state, double *unused, double *out_1397971963374937354);
void car_h_31(double *state, double *unused, double *out_7210849558669832080);
void car_H_31(double *state, double *unused, double *out_686508712749912837);
void car_predict(double *in_x, double *in_P, double *in_Q, double dt);
void car_set_rotational_inertia(double x);
void car_set_center_to_front(double x);
void car_set_center_to_rear(double x);
void car_set_stiffness_front(double x);
void car_set_stiffness_rear(double x);
}
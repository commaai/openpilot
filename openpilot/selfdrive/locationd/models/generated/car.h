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
void car_err_fun(double *nom_x, double *delta_x, double *out_1716799475211549043);
void car_inv_err_fun(double *nom_x, double *true_x, double *out_7982880303412870585);
void car_H_mod_fun(double *state, double *out_2355053664117395665);
void car_f_fun(double *state, double dt, double *out_5058500483219655767);
void car_F_fun(double *state, double dt, double *out_460355678579151541);
void car_h_25(double *state, double *unused, double *out_2909805627986042899);
void car_H_25(double *state, double *unused, double *out_8170352376618296146);
void car_h_24(double *state, double *unused, double *out_671461994208923343);
void car_H_24(double *state, double *unused, double *out_1516146918510110389);
void car_h_30(double *state, double *unused, double *out_4971467022768006286);
void car_H_30(double *state, double *unused, double *out_5748695366963647272);
void car_h_26(double *state, double *unused, double *out_5914976875669668721);
void car_H_26(double *state, double *unused, double *out_6534888378217199246);
void car_h_27(double *state, double *unused, double *out_2306489743309565382);
void car_H_27(double *state, double *unused, double *out_3573932055163222361);
void car_h_29(double *state, double *unused, double *out_1555193733118936270);
void car_H_29(double *state, double *unused, double *out_6258926711278039456);
void car_h_28(double *state, double *unused, double *out_30960925696513248);
void car_H_28(double *state, double *unused, double *out_8222556982843365707);
void car_h_31(double *state, double *unused, double *out_5857531618341527860);
void car_H_31(double *state, double *unused, double *out_5908680275983847770);
void car_predict(double *in_x, double *in_P, double *in_Q, double dt);
void car_set_rotational_inertia(double x);
void car_set_center_to_front(double x);
void car_set_center_to_rear(double x);
void car_set_stiffness_front(double x);
void car_set_stiffness_rear(double x);
}
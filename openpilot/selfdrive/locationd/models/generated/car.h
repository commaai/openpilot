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
void car_err_fun(double *nom_x, double *delta_x, double *out_8756524501680961771);
void car_inv_err_fun(double *nom_x, double *true_x, double *out_5754781424420612095);
void car_H_mod_fun(double *state, double *out_1013874819229588748);
void car_f_fun(double *state, double dt, double *out_3234256533865573642);
void car_F_fun(double *state, double dt, double *out_6598429800293555919);
void car_h_25(double *state, double *unused, double *out_6223914101515302468);
void car_H_25(double *state, double *unused, double *out_8239681028567725631);
void car_h_24(double *state, double *unused, double *out_6038029979876942178);
void car_H_24(double *state, double *unused, double *out_978997859072630760);
void car_h_30(double *state, double *unused, double *out_2283758080689496002);
void car_H_30(double *state, double *unused, double *out_3711984698440117433);
void car_h_26(double *state, double *unused, double *out_6619738546920039949);
void car_H_26(double *state, double *unused, double *out_4498177709693669407);
void car_h_27(double *state, double *unused, double *out_1222240833854456823);
void car_H_27(double *state, double *unused, double *out_5935578769624060650);
void car_h_29(double *state, double *unused, double *out_5365587092621838340);
void car_H_29(double *state, double *unused, double *out_4222216042754509617);
void car_h_28(double *state, double *unused, double *out_7798302578586019619);
void car_H_28(double *state, double *unused, double *out_860182974315020957);
void car_h_31(double *state, double *unused, double *out_1539351155305369973);
void car_H_31(double *state, double *unused, double *out_3871969607460317931);
void car_predict(double *in_x, double *in_P, double *in_Q, double dt);
void car_set_rotational_inertia(double x);
void car_set_center_to_front(double x);
void car_set_center_to_rear(double x);
void car_set_stiffness_front(double x);
void car_set_stiffness_rear(double x);
}
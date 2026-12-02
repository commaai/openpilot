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
void car_err_fun(double *nom_x, double *delta_x, double *out_5290398594853893570);
void car_inv_err_fun(double *nom_x, double *true_x, double *out_7681143801288521244);
void car_H_mod_fun(double *state, double *out_4702180870076210517);
void car_f_fun(double *state, double dt, double *out_3995647120899367470);
void car_F_fun(double *state, double dt, double *out_8832141127472360061);
void car_h_25(double *state, double *unused, double *out_8095058401700791313);
void car_H_25(double *state, double *unused, double *out_201510955108454323);
void car_h_24(double *state, double *unused, double *out_4086635874904700624);
void car_H_24(double *state, double *unused, double *out_2378725378715604296);
void car_h_30(double *state, double *unused, double *out_1939611205860131184);
void car_H_30(double *state, double *unused, double *out_2719843913615702950);
void car_h_26(double *state, double *unused, double *out_2542927090536608701);
void car_H_26(double *state, double *unused, double *out_3539992363765601901);
void car_h_27(double *state, double *unused, double *out_1369716500001919538);
void car_H_27(double *state, double *unused, double *out_545080601815278039);
void car_h_29(double *state, double *unused, double *out_3938674281698583904);
void car_H_29(double *state, double *unused, double *out_3230075257930095134);
void car_h_28(double *state, double *unused, double *out_1973032384678397055);
void car_H_28(double *state, double *unused, double *out_1852323759139435440);
void car_h_31(double *state, double *unused, double *out_4975642576500789980);
void car_H_31(double *state, double *unused, double *out_4166200465998953377);
void car_predict(double *in_x, double *in_P, double *in_Q, double dt);
void car_set_rotational_inertia(double x);
void car_set_center_to_front(double x);
void car_set_center_to_rear(double x);
void car_set_stiffness_front(double x);
void car_set_stiffness_rear(double x);
}
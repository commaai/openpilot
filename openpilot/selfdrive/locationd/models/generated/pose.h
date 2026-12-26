#pragma once
#include "rednose/helpers/ekf.h"
extern "C" {
void pose_update_4(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_10(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_13(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_14(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_err_fun(double *nom_x, double *delta_x, double *out_626044270978999520);
void pose_inv_err_fun(double *nom_x, double *true_x, double *out_1012761649449902437);
void pose_H_mod_fun(double *state, double *out_1596189158012909056);
void pose_f_fun(double *state, double dt, double *out_2329735366132582086);
void pose_F_fun(double *state, double dt, double *out_5602510764883370418);
void pose_h_4(double *state, double *unused, double *out_2860762197335487394);
void pose_H_4(double *state, double *unused, double *out_2794136639895807160);
void pose_h_10(double *state, double *unused, double *out_5973809242716159187);
void pose_H_10(double *state, double *unused, double *out_5448509873725153204);
void pose_h_13(double *state, double *unused, double *out_14679133226459862);
void pose_H_13(double *state, double *unused, double *out_1039618823406716864);
void pose_h_14(double *state, double *unused, double *out_2793714252408113519);
void pose_H_14(double *state, double *unused, double *out_288651792399565136);
void pose_predict(double *in_x, double *in_P, double *in_Q, double dt);
}
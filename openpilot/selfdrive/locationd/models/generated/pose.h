#pragma once
#include "rednose/helpers/ekf.h"
extern "C" {
void pose_update_4(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_10(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_13(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_14(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_err_fun(double *nom_x, double *delta_x, double *out_943818895446834990);
void pose_inv_err_fun(double *nom_x, double *true_x, double *out_588032843607569843);
void pose_H_mod_fun(double *state, double *out_8072727750478533771);
void pose_f_fun(double *state, double dt, double *out_5768713683465338587);
void pose_F_fun(double *state, double dt, double *out_5615440754110996009);
void pose_h_4(double *state, double *unused, double *out_6325643168558632571);
void pose_H_4(double *state, double *unused, double *out_6253029024572236910);
void pose_h_10(double *state, double *unused, double *out_2494180351787763756);
void pose_H_10(double *state, double *unused, double *out_4284659763483957586);
void pose_h_13(double *state, double *unused, double *out_7717333002027547222);
void pose_H_13(double *state, double *unused, double *out_8981441223804981905);
void pose_h_14(double *state, double *unused, double *out_1399123158254270515);
void pose_H_14(double *state, double *unused, double *out_8230474192797830177);
void pose_predict(double *in_x, double *in_P, double *in_Q, double dt);
}
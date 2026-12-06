#pragma once
#include "rednose/helpers/ekf.h"
extern "C" {
void pose_update_4(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_10(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_13(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_14(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_err_fun(double *nom_x, double *delta_x, double *out_8652511647001690639);
void pose_inv_err_fun(double *nom_x, double *true_x, double *out_6598502970573123164);
void pose_H_mod_fun(double *state, double *out_4793385695492758175);
void pose_f_fun(double *state, double dt, double *out_2666217112483625122);
void pose_F_fun(double *state, double dt, double *out_1704911257889253654);
void pose_h_4(double *state, double *unused, double *out_6653162854853882881);
void pose_H_4(double *state, double *unused, double *out_1054696111259200546);
void pose_h_10(double *state, double *unused, double *out_7491567066424652701);
void pose_H_10(double *state, double *unused, double *out_5436792322224977215);
void pose_h_13(double *state, double *unused, double *out_1148628369733628082);
void pose_H_13(double *state, double *unused, double *out_2157577714073132255);
void pose_h_14(double *state, double *unused, double *out_2355907675332712602);
void pose_H_14(double *state, double *unused, double *out_2908544745080283983);
void pose_predict(double *in_x, double *in_P, double *in_Q, double dt);
}
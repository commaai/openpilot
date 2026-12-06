#pragma once
#include "rednose/helpers/ekf.h"
extern "C" {
void pose_update_4(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_10(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_13(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_14(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_err_fun(double *nom_x, double *delta_x, double *out_5343651080990610193);
void pose_inv_err_fun(double *nom_x, double *true_x, double *out_8869058828078296686);
void pose_H_mod_fun(double *state, double *out_738745852304068105);
void pose_f_fun(double *state, double dt, double *out_374064468631807145);
void pose_F_fun(double *state, double dt, double *out_1506154426989793831);
void pose_h_4(double *state, double *unused, double *out_617905430348623);
void pose_H_4(double *state, double *unused, double *out_8939050736277292872);
void pose_h_10(double *state, double *unused, double *out_2703635755238932664);
void pose_H_10(double *state, double *unused, double *out_2621263509537528209);
void pose_h_13(double *state, double *unused, double *out_7416996686593676621);
void pose_H_13(double *state, double *unused, double *out_1897062129115557815);
void pose_h_14(double *state, double *unused, double *out_458579580212827819);
void pose_H_14(double *state, double *unused, double *out_5544452481092774215);
void pose_predict(double *in_x, double *in_P, double *in_Q, double dt);
}
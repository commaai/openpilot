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
void car_err_fun(double *nom_x, double *delta_x, double *out_8898225596288452232);
void car_inv_err_fun(double *nom_x, double *true_x, double *out_1717128188063944257);
void car_H_mod_fun(double *state, double *out_5046237181753324583);
void car_f_fun(double *state, double dt, double *out_2787221517829479091);
void car_F_fun(double *state, double dt, double *out_4349942127588091616);
void car_h_25(double *state, double *unused, double *out_2573032626507577544);
void car_H_25(double *state, double *unused, double *out_4146951044158912654);
void car_h_24(double *state, double *unused, double *out_189310289310178475);
void car_H_24(double *state, double *unused, double *out_5081114141910282571);
void car_h_30(double *state, double *unused, double *out_1747380520719734688);
void car_H_30(double *state, double *unused, double *out_8674647374286520852);
void car_h_26(double *state, double *unused, double *out_3254292746941110957);
void car_H_26(double *state, double *unused, double *out_7888454363032968878);
void car_h_27(double *state, double *unused, double *out_3176348511184055061);
void car_H_27(double *state, double *unused, double *out_6451053303102577635);
void car_h_29(double *state, double *unused, double *out_6813798039438077411);
void car_H_29(double *state, double *unused, double *out_8164416029972128668);
void car_h_28(double *state, double *unused, double *out_571943190375357410);
void car_H_28(double *state, double *unused, double *out_5199929026667892374);
void car_h_31(double *state, double *unused, double *out_374693363847907417);
void car_H_31(double *state, double *unused, double *out_8514662465266320354);
void car_predict(double *in_x, double *in_P, double *in_Q, double dt);
void car_set_rotational_inertia(double x);
void car_set_center_to_front(double x);
void car_set_center_to_rear(double x);
void car_set_stiffness_front(double x);
void car_set_stiffness_rear(double x);
}
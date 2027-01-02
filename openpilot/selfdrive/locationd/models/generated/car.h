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
void car_err_fun(double *nom_x, double *delta_x, double *out_1489055496564263974);
void car_inv_err_fun(double *nom_x, double *true_x, double *out_8657221328435077148);
void car_H_mod_fun(double *state, double *out_8690521283976454454);
void car_f_fun(double *state, double dt, double *out_1717442555602459788);
void car_F_fun(double *state, double dt, double *out_5047250212647429382);
void car_h_25(double *state, double *unused, double *out_5676642816994517675);
void car_H_25(double *state, double *unused, double *out_502666941935782783);
void car_h_24(double *state, double *unused, double *out_6489047852202482022);
void car_H_24(double *state, double *unused, double *out_2675316540941282349);
void car_h_30(double *state, double *unused, double *out_8908417780286532289);
void car_H_30(double *state, double *unused, double *out_6414023399555833972);
void car_h_26(double *state, double *unused, double *out_7760637283775276491);
void car_H_26(double *state, double *unused, double *out_4244170260809839007);
void car_h_27(double *state, double *unused, double *out_5230972772058164538);
void car_H_27(double *state, double *unused, double *out_4239260087755409061);
void car_h_29(double *state, double *unused, double *out_8305101895610054772);
void car_H_29(double *state, double *unused, double *out_6924254743870226156);
void car_h_28(double *state, double *unused, double *out_900741996336077831);
void car_H_28(double *state, double *unused, double *out_2556501656183672546);
void car_h_31(double *state, double *unused, double *out_5755356940948342006);
void car_H_31(double *state, double *unused, double *out_472020980058822355);
void car_predict(double *in_x, double *in_P, double *in_Q, double dt);
void car_set_rotational_inertia(double x);
void car_set_center_to_front(double x);
void car_set_center_to_rear(double x);
void car_set_stiffness_front(double x);
void car_set_stiffness_rear(double x);
}
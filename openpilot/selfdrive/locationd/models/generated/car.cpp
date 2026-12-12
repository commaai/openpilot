#include "car.h"

namespace {
#define DIM 9
#define EDIM 9
#define MEDIM 9
typedef void (*Hfun)(double *, double *, double *);

double rotational_inertia;

void set_rotational_inertia(double x){ rotational_inertia = x;}

double center_to_front;

void set_center_to_front(double x){ center_to_front = x;}

double center_to_rear;

void set_center_to_rear(double x){ center_to_rear = x;}

double stiffness_front;

void set_stiffness_front(double x){ stiffness_front = x;}

double stiffness_rear;

void set_stiffness_rear(double x){ stiffness_rear = x;}
const static double MAHA_THRESH_25 = 3.8414588206941227;
const static double MAHA_THRESH_24 = 5.991464547107981;
const static double MAHA_THRESH_30 = 3.8414588206941227;
const static double MAHA_THRESH_26 = 3.8414588206941227;
const static double MAHA_THRESH_27 = 3.8414588206941227;
const static double MAHA_THRESH_29 = 3.8414588206941227;
const static double MAHA_THRESH_28 = 3.8414588206941227;
const static double MAHA_THRESH_31 = 3.8414588206941227;

/******************************************************************************
 *                      Code generated with SymPy 1.14.0                      *
 *                                                                            *
 *              See http://www.sympy.org/ for more information.               *
 *                                                                            *
 *                         This file is part of 'ekf'                         *
 ******************************************************************************/
void err_fun(double *nom_x, double *delta_x, double *out_4476269873987498171) {
   out_4476269873987498171[0] = delta_x[0] + nom_x[0];
   out_4476269873987498171[1] = delta_x[1] + nom_x[1];
   out_4476269873987498171[2] = delta_x[2] + nom_x[2];
   out_4476269873987498171[3] = delta_x[3] + nom_x[3];
   out_4476269873987498171[4] = delta_x[4] + nom_x[4];
   out_4476269873987498171[5] = delta_x[5] + nom_x[5];
   out_4476269873987498171[6] = delta_x[6] + nom_x[6];
   out_4476269873987498171[7] = delta_x[7] + nom_x[7];
   out_4476269873987498171[8] = delta_x[8] + nom_x[8];
}
void inv_err_fun(double *nom_x, double *true_x, double *out_3913539031331753812) {
   out_3913539031331753812[0] = -nom_x[0] + true_x[0];
   out_3913539031331753812[1] = -nom_x[1] + true_x[1];
   out_3913539031331753812[2] = -nom_x[2] + true_x[2];
   out_3913539031331753812[3] = -nom_x[3] + true_x[3];
   out_3913539031331753812[4] = -nom_x[4] + true_x[4];
   out_3913539031331753812[5] = -nom_x[5] + true_x[5];
   out_3913539031331753812[6] = -nom_x[6] + true_x[6];
   out_3913539031331753812[7] = -nom_x[7] + true_x[7];
   out_3913539031331753812[8] = -nom_x[8] + true_x[8];
}
void H_mod_fun(double *state, double *out_3020013636548362406) {
   out_3020013636548362406[0] = 1.0;
   out_3020013636548362406[1] = 0.0;
   out_3020013636548362406[2] = 0.0;
   out_3020013636548362406[3] = 0.0;
   out_3020013636548362406[4] = 0.0;
   out_3020013636548362406[5] = 0.0;
   out_3020013636548362406[6] = 0.0;
   out_3020013636548362406[7] = 0.0;
   out_3020013636548362406[8] = 0.0;
   out_3020013636548362406[9] = 0.0;
   out_3020013636548362406[10] = 1.0;
   out_3020013636548362406[11] = 0.0;
   out_3020013636548362406[12] = 0.0;
   out_3020013636548362406[13] = 0.0;
   out_3020013636548362406[14] = 0.0;
   out_3020013636548362406[15] = 0.0;
   out_3020013636548362406[16] = 0.0;
   out_3020013636548362406[17] = 0.0;
   out_3020013636548362406[18] = 0.0;
   out_3020013636548362406[19] = 0.0;
   out_3020013636548362406[20] = 1.0;
   out_3020013636548362406[21] = 0.0;
   out_3020013636548362406[22] = 0.0;
   out_3020013636548362406[23] = 0.0;
   out_3020013636548362406[24] = 0.0;
   out_3020013636548362406[25] = 0.0;
   out_3020013636548362406[26] = 0.0;
   out_3020013636548362406[27] = 0.0;
   out_3020013636548362406[28] = 0.0;
   out_3020013636548362406[29] = 0.0;
   out_3020013636548362406[30] = 1.0;
   out_3020013636548362406[31] = 0.0;
   out_3020013636548362406[32] = 0.0;
   out_3020013636548362406[33] = 0.0;
   out_3020013636548362406[34] = 0.0;
   out_3020013636548362406[35] = 0.0;
   out_3020013636548362406[36] = 0.0;
   out_3020013636548362406[37] = 0.0;
   out_3020013636548362406[38] = 0.0;
   out_3020013636548362406[39] = 0.0;
   out_3020013636548362406[40] = 1.0;
   out_3020013636548362406[41] = 0.0;
   out_3020013636548362406[42] = 0.0;
   out_3020013636548362406[43] = 0.0;
   out_3020013636548362406[44] = 0.0;
   out_3020013636548362406[45] = 0.0;
   out_3020013636548362406[46] = 0.0;
   out_3020013636548362406[47] = 0.0;
   out_3020013636548362406[48] = 0.0;
   out_3020013636548362406[49] = 0.0;
   out_3020013636548362406[50] = 1.0;
   out_3020013636548362406[51] = 0.0;
   out_3020013636548362406[52] = 0.0;
   out_3020013636548362406[53] = 0.0;
   out_3020013636548362406[54] = 0.0;
   out_3020013636548362406[55] = 0.0;
   out_3020013636548362406[56] = 0.0;
   out_3020013636548362406[57] = 0.0;
   out_3020013636548362406[58] = 0.0;
   out_3020013636548362406[59] = 0.0;
   out_3020013636548362406[60] = 1.0;
   out_3020013636548362406[61] = 0.0;
   out_3020013636548362406[62] = 0.0;
   out_3020013636548362406[63] = 0.0;
   out_3020013636548362406[64] = 0.0;
   out_3020013636548362406[65] = 0.0;
   out_3020013636548362406[66] = 0.0;
   out_3020013636548362406[67] = 0.0;
   out_3020013636548362406[68] = 0.0;
   out_3020013636548362406[69] = 0.0;
   out_3020013636548362406[70] = 1.0;
   out_3020013636548362406[71] = 0.0;
   out_3020013636548362406[72] = 0.0;
   out_3020013636548362406[73] = 0.0;
   out_3020013636548362406[74] = 0.0;
   out_3020013636548362406[75] = 0.0;
   out_3020013636548362406[76] = 0.0;
   out_3020013636548362406[77] = 0.0;
   out_3020013636548362406[78] = 0.0;
   out_3020013636548362406[79] = 0.0;
   out_3020013636548362406[80] = 1.0;
}
void f_fun(double *state, double dt, double *out_8167147702766493792) {
   out_8167147702766493792[0] = state[0];
   out_8167147702766493792[1] = state[1];
   out_8167147702766493792[2] = state[2];
   out_8167147702766493792[3] = state[3];
   out_8167147702766493792[4] = state[4];
   out_8167147702766493792[5] = dt*(stiffness_front*(-state[2] - state[3] + state[7])*state[0]/state[1] + (-stiffness_front*state[0] - stiffness_rear*state[0])*state[5]/state[4] + ((-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/state[4] - state[4])*state[6] - 9.8100000000000005*state[8]) + state[5];
   out_8167147702766493792[6] = dt*(center_to_front*stiffness_front*(-state[2] - state[3] + state[7])*state[0]/(rotational_inertia*state[1]) + (-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])*state[5]/(rotational_inertia*state[4]) + (-pow(center_to_front, 2)*stiffness_front*state[0] - pow(center_to_rear, 2)*stiffness_rear*state[0])*state[6]/(rotational_inertia*state[4])) + state[6];
   out_8167147702766493792[7] = state[7];
   out_8167147702766493792[8] = state[8];
}
void F_fun(double *state, double dt, double *out_9176584854299002798) {
   out_9176584854299002798[0] = 1;
   out_9176584854299002798[1] = 0;
   out_9176584854299002798[2] = 0;
   out_9176584854299002798[3] = 0;
   out_9176584854299002798[4] = 0;
   out_9176584854299002798[5] = 0;
   out_9176584854299002798[6] = 0;
   out_9176584854299002798[7] = 0;
   out_9176584854299002798[8] = 0;
   out_9176584854299002798[9] = 0;
   out_9176584854299002798[10] = 1;
   out_9176584854299002798[11] = 0;
   out_9176584854299002798[12] = 0;
   out_9176584854299002798[13] = 0;
   out_9176584854299002798[14] = 0;
   out_9176584854299002798[15] = 0;
   out_9176584854299002798[16] = 0;
   out_9176584854299002798[17] = 0;
   out_9176584854299002798[18] = 0;
   out_9176584854299002798[19] = 0;
   out_9176584854299002798[20] = 1;
   out_9176584854299002798[21] = 0;
   out_9176584854299002798[22] = 0;
   out_9176584854299002798[23] = 0;
   out_9176584854299002798[24] = 0;
   out_9176584854299002798[25] = 0;
   out_9176584854299002798[26] = 0;
   out_9176584854299002798[27] = 0;
   out_9176584854299002798[28] = 0;
   out_9176584854299002798[29] = 0;
   out_9176584854299002798[30] = 1;
   out_9176584854299002798[31] = 0;
   out_9176584854299002798[32] = 0;
   out_9176584854299002798[33] = 0;
   out_9176584854299002798[34] = 0;
   out_9176584854299002798[35] = 0;
   out_9176584854299002798[36] = 0;
   out_9176584854299002798[37] = 0;
   out_9176584854299002798[38] = 0;
   out_9176584854299002798[39] = 0;
   out_9176584854299002798[40] = 1;
   out_9176584854299002798[41] = 0;
   out_9176584854299002798[42] = 0;
   out_9176584854299002798[43] = 0;
   out_9176584854299002798[44] = 0;
   out_9176584854299002798[45] = dt*(stiffness_front*(-state[2] - state[3] + state[7])/state[1] + (-stiffness_front - stiffness_rear)*state[5]/state[4] + (-center_to_front*stiffness_front + center_to_rear*stiffness_rear)*state[6]/state[4]);
   out_9176584854299002798[46] = -dt*stiffness_front*(-state[2] - state[3] + state[7])*state[0]/pow(state[1], 2);
   out_9176584854299002798[47] = -dt*stiffness_front*state[0]/state[1];
   out_9176584854299002798[48] = -dt*stiffness_front*state[0]/state[1];
   out_9176584854299002798[49] = dt*(-(-stiffness_front*state[0] - stiffness_rear*state[0])*state[5]/pow(state[4], 2) + (-(-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/pow(state[4], 2) - 1)*state[6]);
   out_9176584854299002798[50] = dt*(-stiffness_front*state[0] - stiffness_rear*state[0])/state[4] + 1;
   out_9176584854299002798[51] = dt*((-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/state[4] - state[4]);
   out_9176584854299002798[52] = dt*stiffness_front*state[0]/state[1];
   out_9176584854299002798[53] = -9.8100000000000005*dt;
   out_9176584854299002798[54] = dt*(center_to_front*stiffness_front*(-state[2] - state[3] + state[7])/(rotational_inertia*state[1]) + (-center_to_front*stiffness_front + center_to_rear*stiffness_rear)*state[5]/(rotational_inertia*state[4]) + (-pow(center_to_front, 2)*stiffness_front - pow(center_to_rear, 2)*stiffness_rear)*state[6]/(rotational_inertia*state[4]));
   out_9176584854299002798[55] = -center_to_front*dt*stiffness_front*(-state[2] - state[3] + state[7])*state[0]/(rotational_inertia*pow(state[1], 2));
   out_9176584854299002798[56] = -center_to_front*dt*stiffness_front*state[0]/(rotational_inertia*state[1]);
   out_9176584854299002798[57] = -center_to_front*dt*stiffness_front*state[0]/(rotational_inertia*state[1]);
   out_9176584854299002798[58] = dt*(-(-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])*state[5]/(rotational_inertia*pow(state[4], 2)) - (-pow(center_to_front, 2)*stiffness_front*state[0] - pow(center_to_rear, 2)*stiffness_rear*state[0])*state[6]/(rotational_inertia*pow(state[4], 2)));
   out_9176584854299002798[59] = dt*(-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/(rotational_inertia*state[4]);
   out_9176584854299002798[60] = dt*(-pow(center_to_front, 2)*stiffness_front*state[0] - pow(center_to_rear, 2)*stiffness_rear*state[0])/(rotational_inertia*state[4]) + 1;
   out_9176584854299002798[61] = center_to_front*dt*stiffness_front*state[0]/(rotational_inertia*state[1]);
   out_9176584854299002798[62] = 0;
   out_9176584854299002798[63] = 0;
   out_9176584854299002798[64] = 0;
   out_9176584854299002798[65] = 0;
   out_9176584854299002798[66] = 0;
   out_9176584854299002798[67] = 0;
   out_9176584854299002798[68] = 0;
   out_9176584854299002798[69] = 0;
   out_9176584854299002798[70] = 1;
   out_9176584854299002798[71] = 0;
   out_9176584854299002798[72] = 0;
   out_9176584854299002798[73] = 0;
   out_9176584854299002798[74] = 0;
   out_9176584854299002798[75] = 0;
   out_9176584854299002798[76] = 0;
   out_9176584854299002798[77] = 0;
   out_9176584854299002798[78] = 0;
   out_9176584854299002798[79] = 0;
   out_9176584854299002798[80] = 1;
}
void h_25(double *state, double *unused, double *out_1186696465799353253) {
   out_1186696465799353253[0] = state[6];
}
void H_25(double *state, double *unused, double *out_6233542211248951973) {
   out_6233542211248951973[0] = 0;
   out_6233542211248951973[1] = 0;
   out_6233542211248951973[2] = 0;
   out_6233542211248951973[3] = 0;
   out_6233542211248951973[4] = 0;
   out_6233542211248951973[5] = 0;
   out_6233542211248951973[6] = 1;
   out_6233542211248951973[7] = 0;
   out_6233542211248951973[8] = 0;
}
void h_24(double *state, double *unused, double *out_7534246955421076977) {
   out_7534246955421076977[0] = state[4];
   out_7534246955421076977[1] = state[5];
}
void H_24(double *state, double *unused, double *out_4060892612243452407) {
   out_4060892612243452407[0] = 0;
   out_4060892612243452407[1] = 0;
   out_4060892612243452407[2] = 0;
   out_4060892612243452407[3] = 0;
   out_4060892612243452407[4] = 1;
   out_4060892612243452407[5] = 0;
   out_4060892612243452407[6] = 0;
   out_4060892612243452407[7] = 0;
   out_4060892612243452407[8] = 0;
   out_4060892612243452407[9] = 0;
   out_4060892612243452407[10] = 0;
   out_4060892612243452407[11] = 0;
   out_4060892612243452407[12] = 0;
   out_4060892612243452407[13] = 0;
   out_4060892612243452407[14] = 1;
   out_4060892612243452407[15] = 0;
   out_4060892612243452407[16] = 0;
   out_4060892612243452407[17] = 0;
}
void h_30(double *state, double *unused, double *out_6694576184954695932) {
   out_6694576184954695932[0] = state[4];
}
void H_30(double *state, double *unused, double *out_8751875169756200600) {
   out_8751875169756200600[0] = 0;
   out_8751875169756200600[1] = 0;
   out_8751875169756200600[2] = 0;
   out_8751875169756200600[3] = 0;
   out_8751875169756200600[4] = 1;
   out_8751875169756200600[5] = 0;
   out_8751875169756200600[6] = 0;
   out_8751875169756200600[7] = 0;
   out_8751875169756200600[8] = 0;
}
void h_26(double *state, double *unused, double *out_1692902917293850287) {
   out_1692902917293850287[0] = state[7];
}
void H_26(double *state, double *unused, double *out_2492038892374895749) {
   out_2492038892374895749[0] = 0;
   out_2492038892374895749[1] = 0;
   out_2492038892374895749[2] = 0;
   out_2492038892374895749[3] = 0;
   out_2492038892374895749[4] = 0;
   out_2492038892374895749[5] = 0;
   out_2492038892374895749[6] = 0;
   out_2492038892374895749[7] = 1;
   out_2492038892374895749[8] = 0;
}
void h_27(double *state, double *unused, double *out_6671780497140185708) {
   out_6671780497140185708[0] = state[3];
}
void H_27(double *state, double *unused, double *out_7471274832769407799) {
   out_7471274832769407799[0] = 0;
   out_7471274832769407799[1] = 0;
   out_7471274832769407799[2] = 0;
   out_7471274832769407799[3] = 1;
   out_7471274832769407799[4] = 0;
   out_7471274832769407799[5] = 0;
   out_7471274832769407799[6] = 0;
   out_7471274832769407799[7] = 0;
   out_7471274832769407799[8] = 0;
}
void h_29(double *state, double *unused, double *out_308186518838369847) {
   out_308186518838369847[0] = state[1];
}
void H_29(double *state, double *unused, double *out_9184637559638958832) {
   out_9184637559638958832[0] = 0;
   out_9184637559638958832[1] = 1;
   out_9184637559638958832[2] = 0;
   out_9184637559638958832[3] = 0;
   out_9184637559638958832[4] = 0;
   out_9184637559638958832[5] = 0;
   out_9184637559638958832[6] = 0;
   out_9184637559638958832[7] = 0;
   out_9184637559638958832[8] = 0;
}
void h_28(double *state, double *unused, double *out_5519138854610318654) {
   out_5519138854610318654[0] = state[0];
}
void H_28(double *state, double *unused, double *out_4179707497001062210) {
   out_4179707497001062210[0] = 1;
   out_4179707497001062210[1] = 0;
   out_4179707497001062210[2] = 0;
   out_4179707497001062210[3] = 0;
   out_4179707497001062210[4] = 0;
   out_4179707497001062210[5] = 0;
   out_4179707497001062210[6] = 0;
   out_4179707497001062210[7] = 0;
   out_4179707497001062210[8] = 0;
}
void h_31(double *state, double *unused, double *out_4824145994053375603) {
   out_4824145994053375603[0] = state[8];
}
void H_31(double *state, double *unused, double *out_1865830790141544273) {
   out_1865830790141544273[0] = 0;
   out_1865830790141544273[1] = 0;
   out_1865830790141544273[2] = 0;
   out_1865830790141544273[3] = 0;
   out_1865830790141544273[4] = 0;
   out_1865830790141544273[5] = 0;
   out_1865830790141544273[6] = 0;
   out_1865830790141544273[7] = 0;
   out_1865830790141544273[8] = 1;
}
#include <eigen3/Eigen/Dense>
#include <iostream>

typedef Eigen::Matrix<double, DIM, DIM, Eigen::RowMajor> DDM;
typedef Eigen::Matrix<double, EDIM, EDIM, Eigen::RowMajor> EEM;
typedef Eigen::Matrix<double, DIM, EDIM, Eigen::RowMajor> DEM;

void predict(double *in_x, double *in_P, double *in_Q, double dt) {
  typedef Eigen::Matrix<double, MEDIM, MEDIM, Eigen::RowMajor> RRM;

  double nx[DIM] = {0};
  double in_F[EDIM*EDIM] = {0};

  // functions from sympy
  f_fun(in_x, dt, nx);
  F_fun(in_x, dt, in_F);


  EEM F(in_F);
  EEM P(in_P);
  EEM Q(in_Q);

  RRM F_main = F.topLeftCorner(MEDIM, MEDIM);
  P.topLeftCorner(MEDIM, MEDIM) = (F_main * P.topLeftCorner(MEDIM, MEDIM)) * F_main.transpose();
  P.topRightCorner(MEDIM, EDIM - MEDIM) = F_main * P.topRightCorner(MEDIM, EDIM - MEDIM);
  P.bottomLeftCorner(EDIM - MEDIM, MEDIM) = P.bottomLeftCorner(EDIM - MEDIM, MEDIM) * F_main.transpose();

  P = P + dt*Q;

  // copy out state
  memcpy(in_x, nx, DIM * sizeof(double));
  memcpy(in_P, P.data(), EDIM * EDIM * sizeof(double));
}

// note: extra_args dim only correct when null space projecting
// otherwise 1
template <int ZDIM, int EADIM, bool MAHA_TEST>
void update(double *in_x, double *in_P, Hfun h_fun, Hfun H_fun, Hfun Hea_fun, double *in_z, double *in_R, double *in_ea, double MAHA_THRESHOLD) {
  typedef Eigen::Matrix<double, ZDIM, ZDIM, Eigen::RowMajor> ZZM;
  typedef Eigen::Matrix<double, ZDIM, DIM, Eigen::RowMajor> ZDM;
  typedef Eigen::Matrix<double, Eigen::Dynamic, EDIM, Eigen::RowMajor> XEM;
  //typedef Eigen::Matrix<double, EDIM, ZDIM, Eigen::RowMajor> EZM;
  typedef Eigen::Matrix<double, Eigen::Dynamic, 1> X1M;
  typedef Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> XXM;

  double in_hx[ZDIM] = {0};
  double in_H[ZDIM * DIM] = {0};
  double in_H_mod[EDIM * DIM] = {0};
  double delta_x[EDIM] = {0};
  double x_new[DIM] = {0};


  // state x, P
  Eigen::Matrix<double, ZDIM, 1> z(in_z);
  EEM P(in_P);
  ZZM pre_R(in_R);

  // functions from sympy
  h_fun(in_x, in_ea, in_hx);
  H_fun(in_x, in_ea, in_H);
  ZDM pre_H(in_H);

  // get y (y = z - hx)
  Eigen::Matrix<double, ZDIM, 1> pre_y(in_hx); pre_y = z - pre_y;
  X1M y; XXM H; XXM R;
  if (Hea_fun){
    typedef Eigen::Matrix<double, ZDIM, EADIM, Eigen::RowMajor> ZAM;
    double in_Hea[ZDIM * EADIM] = {0};
    Hea_fun(in_x, in_ea, in_Hea);
    ZAM Hea(in_Hea);
    XXM A = Hea.transpose().fullPivLu().kernel();


    y = A.transpose() * pre_y;
    H = A.transpose() * pre_H;
    R = A.transpose() * pre_R * A;
  } else {
    y = pre_y;
    H = pre_H;
    R = pre_R;
  }
  // get modified H
  H_mod_fun(in_x, in_H_mod);
  DEM H_mod(in_H_mod);
  XEM H_err = H * H_mod;

  // Do mahalobis distance test
  if (MAHA_TEST){
    XXM a = (H_err * P * H_err.transpose() + R).inverse();
    double maha_dist = y.transpose() * a * y;
    if (maha_dist > MAHA_THRESHOLD){
      R = 1.0e16 * R;
    }
  }

  // Outlier resilient weighting
  double weight = 1;//(1.5)/(1 + y.squaredNorm()/R.sum());

  // kalman gains and I_KH
  XXM S = ((H_err * P) * H_err.transpose()) + R/weight;
  XEM KT = S.fullPivLu().solve(H_err * P.transpose());
  //EZM K = KT.transpose(); TODO: WHY DOES THIS NOT COMPILE?
  //EZM K = S.fullPivLu().solve(H_err * P.transpose()).transpose();
  //std::cout << "Here is the matrix rot:\n" << K << std::endl;
  EEM I_KH = Eigen::Matrix<double, EDIM, EDIM>::Identity() - (KT.transpose() * H_err);

  // update state by injecting dx
  Eigen::Matrix<double, EDIM, 1> dx(delta_x);
  dx  = (KT.transpose() * y);
  memcpy(delta_x, dx.data(), EDIM * sizeof(double));
  err_fun(in_x, delta_x, x_new);
  Eigen::Matrix<double, DIM, 1> x(x_new);

  // update cov
  P = ((I_KH * P) * I_KH.transpose()) + ((KT.transpose() * R) * KT);

  // copy out state
  memcpy(in_x, x.data(), DIM * sizeof(double));
  memcpy(in_P, P.data(), EDIM * EDIM * sizeof(double));
  memcpy(in_z, y.data(), y.rows() * sizeof(double));
}




}
extern "C" {

void car_update_25(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea) {
  update<1, 3, 0>(in_x, in_P, h_25, H_25, NULL, in_z, in_R, in_ea, MAHA_THRESH_25);
}
void car_update_24(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea) {
  update<2, 3, 0>(in_x, in_P, h_24, H_24, NULL, in_z, in_R, in_ea, MAHA_THRESH_24);
}
void car_update_30(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea) {
  update<1, 3, 0>(in_x, in_P, h_30, H_30, NULL, in_z, in_R, in_ea, MAHA_THRESH_30);
}
void car_update_26(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea) {
  update<1, 3, 0>(in_x, in_P, h_26, H_26, NULL, in_z, in_R, in_ea, MAHA_THRESH_26);
}
void car_update_27(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea) {
  update<1, 3, 0>(in_x, in_P, h_27, H_27, NULL, in_z, in_R, in_ea, MAHA_THRESH_27);
}
void car_update_29(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea) {
  update<1, 3, 0>(in_x, in_P, h_29, H_29, NULL, in_z, in_R, in_ea, MAHA_THRESH_29);
}
void car_update_28(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea) {
  update<1, 3, 0>(in_x, in_P, h_28, H_28, NULL, in_z, in_R, in_ea, MAHA_THRESH_28);
}
void car_update_31(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea) {
  update<1, 3, 0>(in_x, in_P, h_31, H_31, NULL, in_z, in_R, in_ea, MAHA_THRESH_31);
}
void car_err_fun(double *nom_x, double *delta_x, double *out_4476269873987498171) {
  err_fun(nom_x, delta_x, out_4476269873987498171);
}
void car_inv_err_fun(double *nom_x, double *true_x, double *out_3913539031331753812) {
  inv_err_fun(nom_x, true_x, out_3913539031331753812);
}
void car_H_mod_fun(double *state, double *out_3020013636548362406) {
  H_mod_fun(state, out_3020013636548362406);
}
void car_f_fun(double *state, double dt, double *out_8167147702766493792) {
  f_fun(state,  dt, out_8167147702766493792);
}
void car_F_fun(double *state, double dt, double *out_9176584854299002798) {
  F_fun(state,  dt, out_9176584854299002798);
}
void car_h_25(double *state, double *unused, double *out_1186696465799353253) {
  h_25(state, unused, out_1186696465799353253);
}
void car_H_25(double *state, double *unused, double *out_6233542211248951973) {
  H_25(state, unused, out_6233542211248951973);
}
void car_h_24(double *state, double *unused, double *out_7534246955421076977) {
  h_24(state, unused, out_7534246955421076977);
}
void car_H_24(double *state, double *unused, double *out_4060892612243452407) {
  H_24(state, unused, out_4060892612243452407);
}
void car_h_30(double *state, double *unused, double *out_6694576184954695932) {
  h_30(state, unused, out_6694576184954695932);
}
void car_H_30(double *state, double *unused, double *out_8751875169756200600) {
  H_30(state, unused, out_8751875169756200600);
}
void car_h_26(double *state, double *unused, double *out_1692902917293850287) {
  h_26(state, unused, out_1692902917293850287);
}
void car_H_26(double *state, double *unused, double *out_2492038892374895749) {
  H_26(state, unused, out_2492038892374895749);
}
void car_h_27(double *state, double *unused, double *out_6671780497140185708) {
  h_27(state, unused, out_6671780497140185708);
}
void car_H_27(double *state, double *unused, double *out_7471274832769407799) {
  H_27(state, unused, out_7471274832769407799);
}
void car_h_29(double *state, double *unused, double *out_308186518838369847) {
  h_29(state, unused, out_308186518838369847);
}
void car_H_29(double *state, double *unused, double *out_9184637559638958832) {
  H_29(state, unused, out_9184637559638958832);
}
void car_h_28(double *state, double *unused, double *out_5519138854610318654) {
  h_28(state, unused, out_5519138854610318654);
}
void car_H_28(double *state, double *unused, double *out_4179707497001062210) {
  H_28(state, unused, out_4179707497001062210);
}
void car_h_31(double *state, double *unused, double *out_4824145994053375603) {
  h_31(state, unused, out_4824145994053375603);
}
void car_H_31(double *state, double *unused, double *out_1865830790141544273) {
  H_31(state, unused, out_1865830790141544273);
}
void car_predict(double *in_x, double *in_P, double *in_Q, double dt) {
  predict(in_x, in_P, in_Q, dt);
}
void car_set_rotational_inertia(double x) {
  set_rotational_inertia(x);
}
void car_set_center_to_front(double x) {
  set_center_to_front(x);
}
void car_set_center_to_rear(double x) {
  set_center_to_rear(x);
}
void car_set_stiffness_front(double x) {
  set_stiffness_front(x);
}
void car_set_stiffness_rear(double x) {
  set_stiffness_rear(x);
}
}

const EKF car = {
  .name = "car",
  .kinds = { 25, 24, 30, 26, 27, 29, 28, 31 },
  .feature_kinds = {  },
  .f_fun = car_f_fun,
  .F_fun = car_F_fun,
  .err_fun = car_err_fun,
  .inv_err_fun = car_inv_err_fun,
  .H_mod_fun = car_H_mod_fun,
  .predict = car_predict,
  .hs = {
    { 25, car_h_25 },
    { 24, car_h_24 },
    { 30, car_h_30 },
    { 26, car_h_26 },
    { 27, car_h_27 },
    { 29, car_h_29 },
    { 28, car_h_28 },
    { 31, car_h_31 },
  },
  .Hs = {
    { 25, car_H_25 },
    { 24, car_H_24 },
    { 30, car_H_30 },
    { 26, car_H_26 },
    { 27, car_H_27 },
    { 29, car_H_29 },
    { 28, car_H_28 },
    { 31, car_H_31 },
  },
  .updates = {
    { 25, car_update_25 },
    { 24, car_update_24 },
    { 30, car_update_30 },
    { 26, car_update_26 },
    { 27, car_update_27 },
    { 29, car_update_29 },
    { 28, car_update_28 },
    { 31, car_update_31 },
  },
  .Hes = {
  },
  .sets = {
    { "rotational_inertia", car_set_rotational_inertia },
    { "center_to_front", car_set_center_to_front },
    { "center_to_rear", car_set_center_to_rear },
    { "stiffness_front", car_set_stiffness_front },
    { "stiffness_rear", car_set_stiffness_rear },
  },
  .extra_routines = {
  },
};

ekf_lib_init(car)

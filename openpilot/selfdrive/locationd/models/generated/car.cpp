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
void err_fun(double *nom_x, double *delta_x, double *out_1716799475211549043) {
   out_1716799475211549043[0] = delta_x[0] + nom_x[0];
   out_1716799475211549043[1] = delta_x[1] + nom_x[1];
   out_1716799475211549043[2] = delta_x[2] + nom_x[2];
   out_1716799475211549043[3] = delta_x[3] + nom_x[3];
   out_1716799475211549043[4] = delta_x[4] + nom_x[4];
   out_1716799475211549043[5] = delta_x[5] + nom_x[5];
   out_1716799475211549043[6] = delta_x[6] + nom_x[6];
   out_1716799475211549043[7] = delta_x[7] + nom_x[7];
   out_1716799475211549043[8] = delta_x[8] + nom_x[8];
}
void inv_err_fun(double *nom_x, double *true_x, double *out_7982880303412870585) {
   out_7982880303412870585[0] = -nom_x[0] + true_x[0];
   out_7982880303412870585[1] = -nom_x[1] + true_x[1];
   out_7982880303412870585[2] = -nom_x[2] + true_x[2];
   out_7982880303412870585[3] = -nom_x[3] + true_x[3];
   out_7982880303412870585[4] = -nom_x[4] + true_x[4];
   out_7982880303412870585[5] = -nom_x[5] + true_x[5];
   out_7982880303412870585[6] = -nom_x[6] + true_x[6];
   out_7982880303412870585[7] = -nom_x[7] + true_x[7];
   out_7982880303412870585[8] = -nom_x[8] + true_x[8];
}
void H_mod_fun(double *state, double *out_2355053664117395665) {
   out_2355053664117395665[0] = 1.0;
   out_2355053664117395665[1] = 0.0;
   out_2355053664117395665[2] = 0.0;
   out_2355053664117395665[3] = 0.0;
   out_2355053664117395665[4] = 0.0;
   out_2355053664117395665[5] = 0.0;
   out_2355053664117395665[6] = 0.0;
   out_2355053664117395665[7] = 0.0;
   out_2355053664117395665[8] = 0.0;
   out_2355053664117395665[9] = 0.0;
   out_2355053664117395665[10] = 1.0;
   out_2355053664117395665[11] = 0.0;
   out_2355053664117395665[12] = 0.0;
   out_2355053664117395665[13] = 0.0;
   out_2355053664117395665[14] = 0.0;
   out_2355053664117395665[15] = 0.0;
   out_2355053664117395665[16] = 0.0;
   out_2355053664117395665[17] = 0.0;
   out_2355053664117395665[18] = 0.0;
   out_2355053664117395665[19] = 0.0;
   out_2355053664117395665[20] = 1.0;
   out_2355053664117395665[21] = 0.0;
   out_2355053664117395665[22] = 0.0;
   out_2355053664117395665[23] = 0.0;
   out_2355053664117395665[24] = 0.0;
   out_2355053664117395665[25] = 0.0;
   out_2355053664117395665[26] = 0.0;
   out_2355053664117395665[27] = 0.0;
   out_2355053664117395665[28] = 0.0;
   out_2355053664117395665[29] = 0.0;
   out_2355053664117395665[30] = 1.0;
   out_2355053664117395665[31] = 0.0;
   out_2355053664117395665[32] = 0.0;
   out_2355053664117395665[33] = 0.0;
   out_2355053664117395665[34] = 0.0;
   out_2355053664117395665[35] = 0.0;
   out_2355053664117395665[36] = 0.0;
   out_2355053664117395665[37] = 0.0;
   out_2355053664117395665[38] = 0.0;
   out_2355053664117395665[39] = 0.0;
   out_2355053664117395665[40] = 1.0;
   out_2355053664117395665[41] = 0.0;
   out_2355053664117395665[42] = 0.0;
   out_2355053664117395665[43] = 0.0;
   out_2355053664117395665[44] = 0.0;
   out_2355053664117395665[45] = 0.0;
   out_2355053664117395665[46] = 0.0;
   out_2355053664117395665[47] = 0.0;
   out_2355053664117395665[48] = 0.0;
   out_2355053664117395665[49] = 0.0;
   out_2355053664117395665[50] = 1.0;
   out_2355053664117395665[51] = 0.0;
   out_2355053664117395665[52] = 0.0;
   out_2355053664117395665[53] = 0.0;
   out_2355053664117395665[54] = 0.0;
   out_2355053664117395665[55] = 0.0;
   out_2355053664117395665[56] = 0.0;
   out_2355053664117395665[57] = 0.0;
   out_2355053664117395665[58] = 0.0;
   out_2355053664117395665[59] = 0.0;
   out_2355053664117395665[60] = 1.0;
   out_2355053664117395665[61] = 0.0;
   out_2355053664117395665[62] = 0.0;
   out_2355053664117395665[63] = 0.0;
   out_2355053664117395665[64] = 0.0;
   out_2355053664117395665[65] = 0.0;
   out_2355053664117395665[66] = 0.0;
   out_2355053664117395665[67] = 0.0;
   out_2355053664117395665[68] = 0.0;
   out_2355053664117395665[69] = 0.0;
   out_2355053664117395665[70] = 1.0;
   out_2355053664117395665[71] = 0.0;
   out_2355053664117395665[72] = 0.0;
   out_2355053664117395665[73] = 0.0;
   out_2355053664117395665[74] = 0.0;
   out_2355053664117395665[75] = 0.0;
   out_2355053664117395665[76] = 0.0;
   out_2355053664117395665[77] = 0.0;
   out_2355053664117395665[78] = 0.0;
   out_2355053664117395665[79] = 0.0;
   out_2355053664117395665[80] = 1.0;
}
void f_fun(double *state, double dt, double *out_5058500483219655767) {
   out_5058500483219655767[0] = state[0];
   out_5058500483219655767[1] = state[1];
   out_5058500483219655767[2] = state[2];
   out_5058500483219655767[3] = state[3];
   out_5058500483219655767[4] = state[4];
   out_5058500483219655767[5] = dt*(stiffness_front*(-state[2] - state[3] + state[7])*state[0]/state[1] + (-stiffness_front*state[0] - stiffness_rear*state[0])*state[5]/state[4] + ((-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/state[4] - state[4])*state[6] - 9.8100000000000005*state[8]) + state[5];
   out_5058500483219655767[6] = dt*(center_to_front*stiffness_front*(-state[2] - state[3] + state[7])*state[0]/(rotational_inertia*state[1]) + (-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])*state[5]/(rotational_inertia*state[4]) + (-pow(center_to_front, 2)*stiffness_front*state[0] - pow(center_to_rear, 2)*stiffness_rear*state[0])*state[6]/(rotational_inertia*state[4])) + state[6];
   out_5058500483219655767[7] = state[7];
   out_5058500483219655767[8] = state[8];
}
void F_fun(double *state, double dt, double *out_460355678579151541) {
   out_460355678579151541[0] = 1;
   out_460355678579151541[1] = 0;
   out_460355678579151541[2] = 0;
   out_460355678579151541[3] = 0;
   out_460355678579151541[4] = 0;
   out_460355678579151541[5] = 0;
   out_460355678579151541[6] = 0;
   out_460355678579151541[7] = 0;
   out_460355678579151541[8] = 0;
   out_460355678579151541[9] = 0;
   out_460355678579151541[10] = 1;
   out_460355678579151541[11] = 0;
   out_460355678579151541[12] = 0;
   out_460355678579151541[13] = 0;
   out_460355678579151541[14] = 0;
   out_460355678579151541[15] = 0;
   out_460355678579151541[16] = 0;
   out_460355678579151541[17] = 0;
   out_460355678579151541[18] = 0;
   out_460355678579151541[19] = 0;
   out_460355678579151541[20] = 1;
   out_460355678579151541[21] = 0;
   out_460355678579151541[22] = 0;
   out_460355678579151541[23] = 0;
   out_460355678579151541[24] = 0;
   out_460355678579151541[25] = 0;
   out_460355678579151541[26] = 0;
   out_460355678579151541[27] = 0;
   out_460355678579151541[28] = 0;
   out_460355678579151541[29] = 0;
   out_460355678579151541[30] = 1;
   out_460355678579151541[31] = 0;
   out_460355678579151541[32] = 0;
   out_460355678579151541[33] = 0;
   out_460355678579151541[34] = 0;
   out_460355678579151541[35] = 0;
   out_460355678579151541[36] = 0;
   out_460355678579151541[37] = 0;
   out_460355678579151541[38] = 0;
   out_460355678579151541[39] = 0;
   out_460355678579151541[40] = 1;
   out_460355678579151541[41] = 0;
   out_460355678579151541[42] = 0;
   out_460355678579151541[43] = 0;
   out_460355678579151541[44] = 0;
   out_460355678579151541[45] = dt*(stiffness_front*(-state[2] - state[3] + state[7])/state[1] + (-stiffness_front - stiffness_rear)*state[5]/state[4] + (-center_to_front*stiffness_front + center_to_rear*stiffness_rear)*state[6]/state[4]);
   out_460355678579151541[46] = -dt*stiffness_front*(-state[2] - state[3] + state[7])*state[0]/pow(state[1], 2);
   out_460355678579151541[47] = -dt*stiffness_front*state[0]/state[1];
   out_460355678579151541[48] = -dt*stiffness_front*state[0]/state[1];
   out_460355678579151541[49] = dt*(-(-stiffness_front*state[0] - stiffness_rear*state[0])*state[5]/pow(state[4], 2) + (-(-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/pow(state[4], 2) - 1)*state[6]);
   out_460355678579151541[50] = dt*(-stiffness_front*state[0] - stiffness_rear*state[0])/state[4] + 1;
   out_460355678579151541[51] = dt*((-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/state[4] - state[4]);
   out_460355678579151541[52] = dt*stiffness_front*state[0]/state[1];
   out_460355678579151541[53] = -9.8100000000000005*dt;
   out_460355678579151541[54] = dt*(center_to_front*stiffness_front*(-state[2] - state[3] + state[7])/(rotational_inertia*state[1]) + (-center_to_front*stiffness_front + center_to_rear*stiffness_rear)*state[5]/(rotational_inertia*state[4]) + (-pow(center_to_front, 2)*stiffness_front - pow(center_to_rear, 2)*stiffness_rear)*state[6]/(rotational_inertia*state[4]));
   out_460355678579151541[55] = -center_to_front*dt*stiffness_front*(-state[2] - state[3] + state[7])*state[0]/(rotational_inertia*pow(state[1], 2));
   out_460355678579151541[56] = -center_to_front*dt*stiffness_front*state[0]/(rotational_inertia*state[1]);
   out_460355678579151541[57] = -center_to_front*dt*stiffness_front*state[0]/(rotational_inertia*state[1]);
   out_460355678579151541[58] = dt*(-(-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])*state[5]/(rotational_inertia*pow(state[4], 2)) - (-pow(center_to_front, 2)*stiffness_front*state[0] - pow(center_to_rear, 2)*stiffness_rear*state[0])*state[6]/(rotational_inertia*pow(state[4], 2)));
   out_460355678579151541[59] = dt*(-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/(rotational_inertia*state[4]);
   out_460355678579151541[60] = dt*(-pow(center_to_front, 2)*stiffness_front*state[0] - pow(center_to_rear, 2)*stiffness_rear*state[0])/(rotational_inertia*state[4]) + 1;
   out_460355678579151541[61] = center_to_front*dt*stiffness_front*state[0]/(rotational_inertia*state[1]);
   out_460355678579151541[62] = 0;
   out_460355678579151541[63] = 0;
   out_460355678579151541[64] = 0;
   out_460355678579151541[65] = 0;
   out_460355678579151541[66] = 0;
   out_460355678579151541[67] = 0;
   out_460355678579151541[68] = 0;
   out_460355678579151541[69] = 0;
   out_460355678579151541[70] = 1;
   out_460355678579151541[71] = 0;
   out_460355678579151541[72] = 0;
   out_460355678579151541[73] = 0;
   out_460355678579151541[74] = 0;
   out_460355678579151541[75] = 0;
   out_460355678579151541[76] = 0;
   out_460355678579151541[77] = 0;
   out_460355678579151541[78] = 0;
   out_460355678579151541[79] = 0;
   out_460355678579151541[80] = 1;
}
void h_25(double *state, double *unused, double *out_2909805627986042899) {
   out_2909805627986042899[0] = state[6];
}
void H_25(double *state, double *unused, double *out_8170352376618296146) {
   out_8170352376618296146[0] = 0;
   out_8170352376618296146[1] = 0;
   out_8170352376618296146[2] = 0;
   out_8170352376618296146[3] = 0;
   out_8170352376618296146[4] = 0;
   out_8170352376618296146[5] = 0;
   out_8170352376618296146[6] = 1;
   out_8170352376618296146[7] = 0;
   out_8170352376618296146[8] = 0;
}
void h_24(double *state, double *unused, double *out_671461994208923343) {
   out_671461994208923343[0] = state[4];
   out_671461994208923343[1] = state[5];
}
void H_24(double *state, double *unused, double *out_1516146918510110389) {
   out_1516146918510110389[0] = 0;
   out_1516146918510110389[1] = 0;
   out_1516146918510110389[2] = 0;
   out_1516146918510110389[3] = 0;
   out_1516146918510110389[4] = 1;
   out_1516146918510110389[5] = 0;
   out_1516146918510110389[6] = 0;
   out_1516146918510110389[7] = 0;
   out_1516146918510110389[8] = 0;
   out_1516146918510110389[9] = 0;
   out_1516146918510110389[10] = 0;
   out_1516146918510110389[11] = 0;
   out_1516146918510110389[12] = 0;
   out_1516146918510110389[13] = 0;
   out_1516146918510110389[14] = 1;
   out_1516146918510110389[15] = 0;
   out_1516146918510110389[16] = 0;
   out_1516146918510110389[17] = 0;
}
void h_30(double *state, double *unused, double *out_4971467022768006286) {
   out_4971467022768006286[0] = state[4];
}
void H_30(double *state, double *unused, double *out_5748695366963647272) {
   out_5748695366963647272[0] = 0;
   out_5748695366963647272[1] = 0;
   out_5748695366963647272[2] = 0;
   out_5748695366963647272[3] = 0;
   out_5748695366963647272[4] = 1;
   out_5748695366963647272[5] = 0;
   out_5748695366963647272[6] = 0;
   out_5748695366963647272[7] = 0;
   out_5748695366963647272[8] = 0;
}
void h_26(double *state, double *unused, double *out_5914976875669668721) {
   out_5914976875669668721[0] = state[7];
}
void H_26(double *state, double *unused, double *out_6534888378217199246) {
   out_6534888378217199246[0] = 0;
   out_6534888378217199246[1] = 0;
   out_6534888378217199246[2] = 0;
   out_6534888378217199246[3] = 0;
   out_6534888378217199246[4] = 0;
   out_6534888378217199246[5] = 0;
   out_6534888378217199246[6] = 0;
   out_6534888378217199246[7] = 1;
   out_6534888378217199246[8] = 0;
}
void h_27(double *state, double *unused, double *out_2306489743309565382) {
   out_2306489743309565382[0] = state[3];
}
void H_27(double *state, double *unused, double *out_3573932055163222361) {
   out_3573932055163222361[0] = 0;
   out_3573932055163222361[1] = 0;
   out_3573932055163222361[2] = 0;
   out_3573932055163222361[3] = 1;
   out_3573932055163222361[4] = 0;
   out_3573932055163222361[5] = 0;
   out_3573932055163222361[6] = 0;
   out_3573932055163222361[7] = 0;
   out_3573932055163222361[8] = 0;
}
void h_29(double *state, double *unused, double *out_1555193733118936270) {
   out_1555193733118936270[0] = state[1];
}
void H_29(double *state, double *unused, double *out_6258926711278039456) {
   out_6258926711278039456[0] = 0;
   out_6258926711278039456[1] = 1;
   out_6258926711278039456[2] = 0;
   out_6258926711278039456[3] = 0;
   out_6258926711278039456[4] = 0;
   out_6258926711278039456[5] = 0;
   out_6258926711278039456[6] = 0;
   out_6258926711278039456[7] = 0;
   out_6258926711278039456[8] = 0;
}
void h_28(double *state, double *unused, double *out_30960925696513248) {
   out_30960925696513248[0] = state[0];
}
void H_28(double *state, double *unused, double *out_8222556982843365707) {
   out_8222556982843365707[0] = 1;
   out_8222556982843365707[1] = 0;
   out_8222556982843365707[2] = 0;
   out_8222556982843365707[3] = 0;
   out_8222556982843365707[4] = 0;
   out_8222556982843365707[5] = 0;
   out_8222556982843365707[6] = 0;
   out_8222556982843365707[7] = 0;
   out_8222556982843365707[8] = 0;
}
void h_31(double *state, double *unused, double *out_5857531618341527860) {
   out_5857531618341527860[0] = state[8];
}
void H_31(double *state, double *unused, double *out_5908680275983847770) {
   out_5908680275983847770[0] = 0;
   out_5908680275983847770[1] = 0;
   out_5908680275983847770[2] = 0;
   out_5908680275983847770[3] = 0;
   out_5908680275983847770[4] = 0;
   out_5908680275983847770[5] = 0;
   out_5908680275983847770[6] = 0;
   out_5908680275983847770[7] = 0;
   out_5908680275983847770[8] = 1;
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
void car_err_fun(double *nom_x, double *delta_x, double *out_1716799475211549043) {
  err_fun(nom_x, delta_x, out_1716799475211549043);
}
void car_inv_err_fun(double *nom_x, double *true_x, double *out_7982880303412870585) {
  inv_err_fun(nom_x, true_x, out_7982880303412870585);
}
void car_H_mod_fun(double *state, double *out_2355053664117395665) {
  H_mod_fun(state, out_2355053664117395665);
}
void car_f_fun(double *state, double dt, double *out_5058500483219655767) {
  f_fun(state,  dt, out_5058500483219655767);
}
void car_F_fun(double *state, double dt, double *out_460355678579151541) {
  F_fun(state,  dt, out_460355678579151541);
}
void car_h_25(double *state, double *unused, double *out_2909805627986042899) {
  h_25(state, unused, out_2909805627986042899);
}
void car_H_25(double *state, double *unused, double *out_8170352376618296146) {
  H_25(state, unused, out_8170352376618296146);
}
void car_h_24(double *state, double *unused, double *out_671461994208923343) {
  h_24(state, unused, out_671461994208923343);
}
void car_H_24(double *state, double *unused, double *out_1516146918510110389) {
  H_24(state, unused, out_1516146918510110389);
}
void car_h_30(double *state, double *unused, double *out_4971467022768006286) {
  h_30(state, unused, out_4971467022768006286);
}
void car_H_30(double *state, double *unused, double *out_5748695366963647272) {
  H_30(state, unused, out_5748695366963647272);
}
void car_h_26(double *state, double *unused, double *out_5914976875669668721) {
  h_26(state, unused, out_5914976875669668721);
}
void car_H_26(double *state, double *unused, double *out_6534888378217199246) {
  H_26(state, unused, out_6534888378217199246);
}
void car_h_27(double *state, double *unused, double *out_2306489743309565382) {
  h_27(state, unused, out_2306489743309565382);
}
void car_H_27(double *state, double *unused, double *out_3573932055163222361) {
  H_27(state, unused, out_3573932055163222361);
}
void car_h_29(double *state, double *unused, double *out_1555193733118936270) {
  h_29(state, unused, out_1555193733118936270);
}
void car_H_29(double *state, double *unused, double *out_6258926711278039456) {
  H_29(state, unused, out_6258926711278039456);
}
void car_h_28(double *state, double *unused, double *out_30960925696513248) {
  h_28(state, unused, out_30960925696513248);
}
void car_H_28(double *state, double *unused, double *out_8222556982843365707) {
  H_28(state, unused, out_8222556982843365707);
}
void car_h_31(double *state, double *unused, double *out_5857531618341527860) {
  h_31(state, unused, out_5857531618341527860);
}
void car_H_31(double *state, double *unused, double *out_5908680275983847770) {
  H_31(state, unused, out_5908680275983847770);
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

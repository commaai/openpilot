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
void err_fun(double *nom_x, double *delta_x, double *out_5290398594853893570) {
   out_5290398594853893570[0] = delta_x[0] + nom_x[0];
   out_5290398594853893570[1] = delta_x[1] + nom_x[1];
   out_5290398594853893570[2] = delta_x[2] + nom_x[2];
   out_5290398594853893570[3] = delta_x[3] + nom_x[3];
   out_5290398594853893570[4] = delta_x[4] + nom_x[4];
   out_5290398594853893570[5] = delta_x[5] + nom_x[5];
   out_5290398594853893570[6] = delta_x[6] + nom_x[6];
   out_5290398594853893570[7] = delta_x[7] + nom_x[7];
   out_5290398594853893570[8] = delta_x[8] + nom_x[8];
}
void inv_err_fun(double *nom_x, double *true_x, double *out_7681143801288521244) {
   out_7681143801288521244[0] = -nom_x[0] + true_x[0];
   out_7681143801288521244[1] = -nom_x[1] + true_x[1];
   out_7681143801288521244[2] = -nom_x[2] + true_x[2];
   out_7681143801288521244[3] = -nom_x[3] + true_x[3];
   out_7681143801288521244[4] = -nom_x[4] + true_x[4];
   out_7681143801288521244[5] = -nom_x[5] + true_x[5];
   out_7681143801288521244[6] = -nom_x[6] + true_x[6];
   out_7681143801288521244[7] = -nom_x[7] + true_x[7];
   out_7681143801288521244[8] = -nom_x[8] + true_x[8];
}
void H_mod_fun(double *state, double *out_4702180870076210517) {
   out_4702180870076210517[0] = 1.0;
   out_4702180870076210517[1] = 0.0;
   out_4702180870076210517[2] = 0.0;
   out_4702180870076210517[3] = 0.0;
   out_4702180870076210517[4] = 0.0;
   out_4702180870076210517[5] = 0.0;
   out_4702180870076210517[6] = 0.0;
   out_4702180870076210517[7] = 0.0;
   out_4702180870076210517[8] = 0.0;
   out_4702180870076210517[9] = 0.0;
   out_4702180870076210517[10] = 1.0;
   out_4702180870076210517[11] = 0.0;
   out_4702180870076210517[12] = 0.0;
   out_4702180870076210517[13] = 0.0;
   out_4702180870076210517[14] = 0.0;
   out_4702180870076210517[15] = 0.0;
   out_4702180870076210517[16] = 0.0;
   out_4702180870076210517[17] = 0.0;
   out_4702180870076210517[18] = 0.0;
   out_4702180870076210517[19] = 0.0;
   out_4702180870076210517[20] = 1.0;
   out_4702180870076210517[21] = 0.0;
   out_4702180870076210517[22] = 0.0;
   out_4702180870076210517[23] = 0.0;
   out_4702180870076210517[24] = 0.0;
   out_4702180870076210517[25] = 0.0;
   out_4702180870076210517[26] = 0.0;
   out_4702180870076210517[27] = 0.0;
   out_4702180870076210517[28] = 0.0;
   out_4702180870076210517[29] = 0.0;
   out_4702180870076210517[30] = 1.0;
   out_4702180870076210517[31] = 0.0;
   out_4702180870076210517[32] = 0.0;
   out_4702180870076210517[33] = 0.0;
   out_4702180870076210517[34] = 0.0;
   out_4702180870076210517[35] = 0.0;
   out_4702180870076210517[36] = 0.0;
   out_4702180870076210517[37] = 0.0;
   out_4702180870076210517[38] = 0.0;
   out_4702180870076210517[39] = 0.0;
   out_4702180870076210517[40] = 1.0;
   out_4702180870076210517[41] = 0.0;
   out_4702180870076210517[42] = 0.0;
   out_4702180870076210517[43] = 0.0;
   out_4702180870076210517[44] = 0.0;
   out_4702180870076210517[45] = 0.0;
   out_4702180870076210517[46] = 0.0;
   out_4702180870076210517[47] = 0.0;
   out_4702180870076210517[48] = 0.0;
   out_4702180870076210517[49] = 0.0;
   out_4702180870076210517[50] = 1.0;
   out_4702180870076210517[51] = 0.0;
   out_4702180870076210517[52] = 0.0;
   out_4702180870076210517[53] = 0.0;
   out_4702180870076210517[54] = 0.0;
   out_4702180870076210517[55] = 0.0;
   out_4702180870076210517[56] = 0.0;
   out_4702180870076210517[57] = 0.0;
   out_4702180870076210517[58] = 0.0;
   out_4702180870076210517[59] = 0.0;
   out_4702180870076210517[60] = 1.0;
   out_4702180870076210517[61] = 0.0;
   out_4702180870076210517[62] = 0.0;
   out_4702180870076210517[63] = 0.0;
   out_4702180870076210517[64] = 0.0;
   out_4702180870076210517[65] = 0.0;
   out_4702180870076210517[66] = 0.0;
   out_4702180870076210517[67] = 0.0;
   out_4702180870076210517[68] = 0.0;
   out_4702180870076210517[69] = 0.0;
   out_4702180870076210517[70] = 1.0;
   out_4702180870076210517[71] = 0.0;
   out_4702180870076210517[72] = 0.0;
   out_4702180870076210517[73] = 0.0;
   out_4702180870076210517[74] = 0.0;
   out_4702180870076210517[75] = 0.0;
   out_4702180870076210517[76] = 0.0;
   out_4702180870076210517[77] = 0.0;
   out_4702180870076210517[78] = 0.0;
   out_4702180870076210517[79] = 0.0;
   out_4702180870076210517[80] = 1.0;
}
void f_fun(double *state, double dt, double *out_3995647120899367470) {
   out_3995647120899367470[0] = state[0];
   out_3995647120899367470[1] = state[1];
   out_3995647120899367470[2] = state[2];
   out_3995647120899367470[3] = state[3];
   out_3995647120899367470[4] = state[4];
   out_3995647120899367470[5] = dt*(stiffness_front*(-state[2] - state[3] + state[7])*state[0]/state[1] + (-stiffness_front*state[0] - stiffness_rear*state[0])*state[5]/state[4] + ((-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/state[4] - state[4])*state[6] - 9.8100000000000005*state[8]) + state[5];
   out_3995647120899367470[6] = dt*(center_to_front*stiffness_front*(-state[2] - state[3] + state[7])*state[0]/(rotational_inertia*state[1]) + (-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])*state[5]/(rotational_inertia*state[4]) + (-pow(center_to_front, 2)*stiffness_front*state[0] - pow(center_to_rear, 2)*stiffness_rear*state[0])*state[6]/(rotational_inertia*state[4])) + state[6];
   out_3995647120899367470[7] = state[7];
   out_3995647120899367470[8] = state[8];
}
void F_fun(double *state, double dt, double *out_8832141127472360061) {
   out_8832141127472360061[0] = 1;
   out_8832141127472360061[1] = 0;
   out_8832141127472360061[2] = 0;
   out_8832141127472360061[3] = 0;
   out_8832141127472360061[4] = 0;
   out_8832141127472360061[5] = 0;
   out_8832141127472360061[6] = 0;
   out_8832141127472360061[7] = 0;
   out_8832141127472360061[8] = 0;
   out_8832141127472360061[9] = 0;
   out_8832141127472360061[10] = 1;
   out_8832141127472360061[11] = 0;
   out_8832141127472360061[12] = 0;
   out_8832141127472360061[13] = 0;
   out_8832141127472360061[14] = 0;
   out_8832141127472360061[15] = 0;
   out_8832141127472360061[16] = 0;
   out_8832141127472360061[17] = 0;
   out_8832141127472360061[18] = 0;
   out_8832141127472360061[19] = 0;
   out_8832141127472360061[20] = 1;
   out_8832141127472360061[21] = 0;
   out_8832141127472360061[22] = 0;
   out_8832141127472360061[23] = 0;
   out_8832141127472360061[24] = 0;
   out_8832141127472360061[25] = 0;
   out_8832141127472360061[26] = 0;
   out_8832141127472360061[27] = 0;
   out_8832141127472360061[28] = 0;
   out_8832141127472360061[29] = 0;
   out_8832141127472360061[30] = 1;
   out_8832141127472360061[31] = 0;
   out_8832141127472360061[32] = 0;
   out_8832141127472360061[33] = 0;
   out_8832141127472360061[34] = 0;
   out_8832141127472360061[35] = 0;
   out_8832141127472360061[36] = 0;
   out_8832141127472360061[37] = 0;
   out_8832141127472360061[38] = 0;
   out_8832141127472360061[39] = 0;
   out_8832141127472360061[40] = 1;
   out_8832141127472360061[41] = 0;
   out_8832141127472360061[42] = 0;
   out_8832141127472360061[43] = 0;
   out_8832141127472360061[44] = 0;
   out_8832141127472360061[45] = dt*(stiffness_front*(-state[2] - state[3] + state[7])/state[1] + (-stiffness_front - stiffness_rear)*state[5]/state[4] + (-center_to_front*stiffness_front + center_to_rear*stiffness_rear)*state[6]/state[4]);
   out_8832141127472360061[46] = -dt*stiffness_front*(-state[2] - state[3] + state[7])*state[0]/pow(state[1], 2);
   out_8832141127472360061[47] = -dt*stiffness_front*state[0]/state[1];
   out_8832141127472360061[48] = -dt*stiffness_front*state[0]/state[1];
   out_8832141127472360061[49] = dt*(-(-stiffness_front*state[0] - stiffness_rear*state[0])*state[5]/pow(state[4], 2) + (-(-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/pow(state[4], 2) - 1)*state[6]);
   out_8832141127472360061[50] = dt*(-stiffness_front*state[0] - stiffness_rear*state[0])/state[4] + 1;
   out_8832141127472360061[51] = dt*((-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/state[4] - state[4]);
   out_8832141127472360061[52] = dt*stiffness_front*state[0]/state[1];
   out_8832141127472360061[53] = -9.8100000000000005*dt;
   out_8832141127472360061[54] = dt*(center_to_front*stiffness_front*(-state[2] - state[3] + state[7])/(rotational_inertia*state[1]) + (-center_to_front*stiffness_front + center_to_rear*stiffness_rear)*state[5]/(rotational_inertia*state[4]) + (-pow(center_to_front, 2)*stiffness_front - pow(center_to_rear, 2)*stiffness_rear)*state[6]/(rotational_inertia*state[4]));
   out_8832141127472360061[55] = -center_to_front*dt*stiffness_front*(-state[2] - state[3] + state[7])*state[0]/(rotational_inertia*pow(state[1], 2));
   out_8832141127472360061[56] = -center_to_front*dt*stiffness_front*state[0]/(rotational_inertia*state[1]);
   out_8832141127472360061[57] = -center_to_front*dt*stiffness_front*state[0]/(rotational_inertia*state[1]);
   out_8832141127472360061[58] = dt*(-(-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])*state[5]/(rotational_inertia*pow(state[4], 2)) - (-pow(center_to_front, 2)*stiffness_front*state[0] - pow(center_to_rear, 2)*stiffness_rear*state[0])*state[6]/(rotational_inertia*pow(state[4], 2)));
   out_8832141127472360061[59] = dt*(-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/(rotational_inertia*state[4]);
   out_8832141127472360061[60] = dt*(-pow(center_to_front, 2)*stiffness_front*state[0] - pow(center_to_rear, 2)*stiffness_rear*state[0])/(rotational_inertia*state[4]) + 1;
   out_8832141127472360061[61] = center_to_front*dt*stiffness_front*state[0]/(rotational_inertia*state[1]);
   out_8832141127472360061[62] = 0;
   out_8832141127472360061[63] = 0;
   out_8832141127472360061[64] = 0;
   out_8832141127472360061[65] = 0;
   out_8832141127472360061[66] = 0;
   out_8832141127472360061[67] = 0;
   out_8832141127472360061[68] = 0;
   out_8832141127472360061[69] = 0;
   out_8832141127472360061[70] = 1;
   out_8832141127472360061[71] = 0;
   out_8832141127472360061[72] = 0;
   out_8832141127472360061[73] = 0;
   out_8832141127472360061[74] = 0;
   out_8832141127472360061[75] = 0;
   out_8832141127472360061[76] = 0;
   out_8832141127472360061[77] = 0;
   out_8832141127472360061[78] = 0;
   out_8832141127472360061[79] = 0;
   out_8832141127472360061[80] = 1;
}
void h_25(double *state, double *unused, double *out_8095058401700791313) {
   out_8095058401700791313[0] = state[6];
}
void H_25(double *state, double *unused, double *out_201510955108454323) {
   out_201510955108454323[0] = 0;
   out_201510955108454323[1] = 0;
   out_201510955108454323[2] = 0;
   out_201510955108454323[3] = 0;
   out_201510955108454323[4] = 0;
   out_201510955108454323[5] = 0;
   out_201510955108454323[6] = 1;
   out_201510955108454323[7] = 0;
   out_201510955108454323[8] = 0;
}
void h_24(double *state, double *unused, double *out_4086635874904700624) {
   out_4086635874904700624[0] = state[4];
   out_4086635874904700624[1] = state[5];
}
void H_24(double *state, double *unused, double *out_2378725378715604296) {
   out_2378725378715604296[0] = 0;
   out_2378725378715604296[1] = 0;
   out_2378725378715604296[2] = 0;
   out_2378725378715604296[3] = 0;
   out_2378725378715604296[4] = 1;
   out_2378725378715604296[5] = 0;
   out_2378725378715604296[6] = 0;
   out_2378725378715604296[7] = 0;
   out_2378725378715604296[8] = 0;
   out_2378725378715604296[9] = 0;
   out_2378725378715604296[10] = 0;
   out_2378725378715604296[11] = 0;
   out_2378725378715604296[12] = 0;
   out_2378725378715604296[13] = 0;
   out_2378725378715604296[14] = 1;
   out_2378725378715604296[15] = 0;
   out_2378725378715604296[16] = 0;
   out_2378725378715604296[17] = 0;
}
void h_30(double *state, double *unused, double *out_1939611205860131184) {
   out_1939611205860131184[0] = state[4];
}
void H_30(double *state, double *unused, double *out_2719843913615702950) {
   out_2719843913615702950[0] = 0;
   out_2719843913615702950[1] = 0;
   out_2719843913615702950[2] = 0;
   out_2719843913615702950[3] = 0;
   out_2719843913615702950[4] = 1;
   out_2719843913615702950[5] = 0;
   out_2719843913615702950[6] = 0;
   out_2719843913615702950[7] = 0;
   out_2719843913615702950[8] = 0;
}
void h_26(double *state, double *unused, double *out_2542927090536608701) {
   out_2542927090536608701[0] = state[7];
}
void H_26(double *state, double *unused, double *out_3539992363765601901) {
   out_3539992363765601901[0] = 0;
   out_3539992363765601901[1] = 0;
   out_3539992363765601901[2] = 0;
   out_3539992363765601901[3] = 0;
   out_3539992363765601901[4] = 0;
   out_3539992363765601901[5] = 0;
   out_3539992363765601901[6] = 0;
   out_3539992363765601901[7] = 1;
   out_3539992363765601901[8] = 0;
}
void h_27(double *state, double *unused, double *out_1369716500001919538) {
   out_1369716500001919538[0] = state[3];
}
void H_27(double *state, double *unused, double *out_545080601815278039) {
   out_545080601815278039[0] = 0;
   out_545080601815278039[1] = 0;
   out_545080601815278039[2] = 0;
   out_545080601815278039[3] = 1;
   out_545080601815278039[4] = 0;
   out_545080601815278039[5] = 0;
   out_545080601815278039[6] = 0;
   out_545080601815278039[7] = 0;
   out_545080601815278039[8] = 0;
}
void h_29(double *state, double *unused, double *out_3938674281698583904) {
   out_3938674281698583904[0] = state[1];
}
void H_29(double *state, double *unused, double *out_3230075257930095134) {
   out_3230075257930095134[0] = 0;
   out_3230075257930095134[1] = 1;
   out_3230075257930095134[2] = 0;
   out_3230075257930095134[3] = 0;
   out_3230075257930095134[4] = 0;
   out_3230075257930095134[5] = 0;
   out_3230075257930095134[6] = 0;
   out_3230075257930095134[7] = 0;
   out_3230075257930095134[8] = 0;
}
void h_28(double *state, double *unused, double *out_1973032384678397055) {
   out_1973032384678397055[0] = state[0];
}
void H_28(double *state, double *unused, double *out_1852323759139435440) {
   out_1852323759139435440[0] = 1;
   out_1852323759139435440[1] = 0;
   out_1852323759139435440[2] = 0;
   out_1852323759139435440[3] = 0;
   out_1852323759139435440[4] = 0;
   out_1852323759139435440[5] = 0;
   out_1852323759139435440[6] = 0;
   out_1852323759139435440[7] = 0;
   out_1852323759139435440[8] = 0;
}
void h_31(double *state, double *unused, double *out_4975642576500789980) {
   out_4975642576500789980[0] = state[8];
}
void H_31(double *state, double *unused, double *out_4166200465998953377) {
   out_4166200465998953377[0] = 0;
   out_4166200465998953377[1] = 0;
   out_4166200465998953377[2] = 0;
   out_4166200465998953377[3] = 0;
   out_4166200465998953377[4] = 0;
   out_4166200465998953377[5] = 0;
   out_4166200465998953377[6] = 0;
   out_4166200465998953377[7] = 0;
   out_4166200465998953377[8] = 1;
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
void car_err_fun(double *nom_x, double *delta_x, double *out_5290398594853893570) {
  err_fun(nom_x, delta_x, out_5290398594853893570);
}
void car_inv_err_fun(double *nom_x, double *true_x, double *out_7681143801288521244) {
  inv_err_fun(nom_x, true_x, out_7681143801288521244);
}
void car_H_mod_fun(double *state, double *out_4702180870076210517) {
  H_mod_fun(state, out_4702180870076210517);
}
void car_f_fun(double *state, double dt, double *out_3995647120899367470) {
  f_fun(state,  dt, out_3995647120899367470);
}
void car_F_fun(double *state, double dt, double *out_8832141127472360061) {
  F_fun(state,  dt, out_8832141127472360061);
}
void car_h_25(double *state, double *unused, double *out_8095058401700791313) {
  h_25(state, unused, out_8095058401700791313);
}
void car_H_25(double *state, double *unused, double *out_201510955108454323) {
  H_25(state, unused, out_201510955108454323);
}
void car_h_24(double *state, double *unused, double *out_4086635874904700624) {
  h_24(state, unused, out_4086635874904700624);
}
void car_H_24(double *state, double *unused, double *out_2378725378715604296) {
  H_24(state, unused, out_2378725378715604296);
}
void car_h_30(double *state, double *unused, double *out_1939611205860131184) {
  h_30(state, unused, out_1939611205860131184);
}
void car_H_30(double *state, double *unused, double *out_2719843913615702950) {
  H_30(state, unused, out_2719843913615702950);
}
void car_h_26(double *state, double *unused, double *out_2542927090536608701) {
  h_26(state, unused, out_2542927090536608701);
}
void car_H_26(double *state, double *unused, double *out_3539992363765601901) {
  H_26(state, unused, out_3539992363765601901);
}
void car_h_27(double *state, double *unused, double *out_1369716500001919538) {
  h_27(state, unused, out_1369716500001919538);
}
void car_H_27(double *state, double *unused, double *out_545080601815278039) {
  H_27(state, unused, out_545080601815278039);
}
void car_h_29(double *state, double *unused, double *out_3938674281698583904) {
  h_29(state, unused, out_3938674281698583904);
}
void car_H_29(double *state, double *unused, double *out_3230075257930095134) {
  H_29(state, unused, out_3230075257930095134);
}
void car_h_28(double *state, double *unused, double *out_1973032384678397055) {
  h_28(state, unused, out_1973032384678397055);
}
void car_H_28(double *state, double *unused, double *out_1852323759139435440) {
  H_28(state, unused, out_1852323759139435440);
}
void car_h_31(double *state, double *unused, double *out_4975642576500789980) {
  h_31(state, unused, out_4975642576500789980);
}
void car_H_31(double *state, double *unused, double *out_4166200465998953377) {
  H_31(state, unused, out_4166200465998953377);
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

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
void err_fun(double *nom_x, double *delta_x, double *out_2756210142551080538) {
   out_2756210142551080538[0] = delta_x[0] + nom_x[0];
   out_2756210142551080538[1] = delta_x[1] + nom_x[1];
   out_2756210142551080538[2] = delta_x[2] + nom_x[2];
   out_2756210142551080538[3] = delta_x[3] + nom_x[3];
   out_2756210142551080538[4] = delta_x[4] + nom_x[4];
   out_2756210142551080538[5] = delta_x[5] + nom_x[5];
   out_2756210142551080538[6] = delta_x[6] + nom_x[6];
   out_2756210142551080538[7] = delta_x[7] + nom_x[7];
   out_2756210142551080538[8] = delta_x[8] + nom_x[8];
}
void inv_err_fun(double *nom_x, double *true_x, double *out_2967808857653233410) {
   out_2967808857653233410[0] = -nom_x[0] + true_x[0];
   out_2967808857653233410[1] = -nom_x[1] + true_x[1];
   out_2967808857653233410[2] = -nom_x[2] + true_x[2];
   out_2967808857653233410[3] = -nom_x[3] + true_x[3];
   out_2967808857653233410[4] = -nom_x[4] + true_x[4];
   out_2967808857653233410[5] = -nom_x[5] + true_x[5];
   out_2967808857653233410[6] = -nom_x[6] + true_x[6];
   out_2967808857653233410[7] = -nom_x[7] + true_x[7];
   out_2967808857653233410[8] = -nom_x[8] + true_x[8];
}
void H_mod_fun(double *state, double *out_2769009331780467925) {
   out_2769009331780467925[0] = 1.0;
   out_2769009331780467925[1] = 0.0;
   out_2769009331780467925[2] = 0.0;
   out_2769009331780467925[3] = 0.0;
   out_2769009331780467925[4] = 0.0;
   out_2769009331780467925[5] = 0.0;
   out_2769009331780467925[6] = 0.0;
   out_2769009331780467925[7] = 0.0;
   out_2769009331780467925[8] = 0.0;
   out_2769009331780467925[9] = 0.0;
   out_2769009331780467925[10] = 1.0;
   out_2769009331780467925[11] = 0.0;
   out_2769009331780467925[12] = 0.0;
   out_2769009331780467925[13] = 0.0;
   out_2769009331780467925[14] = 0.0;
   out_2769009331780467925[15] = 0.0;
   out_2769009331780467925[16] = 0.0;
   out_2769009331780467925[17] = 0.0;
   out_2769009331780467925[18] = 0.0;
   out_2769009331780467925[19] = 0.0;
   out_2769009331780467925[20] = 1.0;
   out_2769009331780467925[21] = 0.0;
   out_2769009331780467925[22] = 0.0;
   out_2769009331780467925[23] = 0.0;
   out_2769009331780467925[24] = 0.0;
   out_2769009331780467925[25] = 0.0;
   out_2769009331780467925[26] = 0.0;
   out_2769009331780467925[27] = 0.0;
   out_2769009331780467925[28] = 0.0;
   out_2769009331780467925[29] = 0.0;
   out_2769009331780467925[30] = 1.0;
   out_2769009331780467925[31] = 0.0;
   out_2769009331780467925[32] = 0.0;
   out_2769009331780467925[33] = 0.0;
   out_2769009331780467925[34] = 0.0;
   out_2769009331780467925[35] = 0.0;
   out_2769009331780467925[36] = 0.0;
   out_2769009331780467925[37] = 0.0;
   out_2769009331780467925[38] = 0.0;
   out_2769009331780467925[39] = 0.0;
   out_2769009331780467925[40] = 1.0;
   out_2769009331780467925[41] = 0.0;
   out_2769009331780467925[42] = 0.0;
   out_2769009331780467925[43] = 0.0;
   out_2769009331780467925[44] = 0.0;
   out_2769009331780467925[45] = 0.0;
   out_2769009331780467925[46] = 0.0;
   out_2769009331780467925[47] = 0.0;
   out_2769009331780467925[48] = 0.0;
   out_2769009331780467925[49] = 0.0;
   out_2769009331780467925[50] = 1.0;
   out_2769009331780467925[51] = 0.0;
   out_2769009331780467925[52] = 0.0;
   out_2769009331780467925[53] = 0.0;
   out_2769009331780467925[54] = 0.0;
   out_2769009331780467925[55] = 0.0;
   out_2769009331780467925[56] = 0.0;
   out_2769009331780467925[57] = 0.0;
   out_2769009331780467925[58] = 0.0;
   out_2769009331780467925[59] = 0.0;
   out_2769009331780467925[60] = 1.0;
   out_2769009331780467925[61] = 0.0;
   out_2769009331780467925[62] = 0.0;
   out_2769009331780467925[63] = 0.0;
   out_2769009331780467925[64] = 0.0;
   out_2769009331780467925[65] = 0.0;
   out_2769009331780467925[66] = 0.0;
   out_2769009331780467925[67] = 0.0;
   out_2769009331780467925[68] = 0.0;
   out_2769009331780467925[69] = 0.0;
   out_2769009331780467925[70] = 1.0;
   out_2769009331780467925[71] = 0.0;
   out_2769009331780467925[72] = 0.0;
   out_2769009331780467925[73] = 0.0;
   out_2769009331780467925[74] = 0.0;
   out_2769009331780467925[75] = 0.0;
   out_2769009331780467925[76] = 0.0;
   out_2769009331780467925[77] = 0.0;
   out_2769009331780467925[78] = 0.0;
   out_2769009331780467925[79] = 0.0;
   out_2769009331780467925[80] = 1.0;
}
void f_fun(double *state, double dt, double *out_2361245923010910943) {
   out_2361245923010910943[0] = state[0];
   out_2361245923010910943[1] = state[1];
   out_2361245923010910943[2] = state[2];
   out_2361245923010910943[3] = state[3];
   out_2361245923010910943[4] = state[4];
   out_2361245923010910943[5] = dt*(stiffness_front*(-state[2] - state[3] + state[7])*state[0]/state[1] + (-stiffness_front*state[0] - stiffness_rear*state[0])*state[5]/state[4] + ((-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/state[4] - state[4])*state[6] - 9.8100000000000005*state[8]) + state[5];
   out_2361245923010910943[6] = dt*(center_to_front*stiffness_front*(-state[2] - state[3] + state[7])*state[0]/(rotational_inertia*state[1]) + (-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])*state[5]/(rotational_inertia*state[4]) + (-pow(center_to_front, 2)*stiffness_front*state[0] - pow(center_to_rear, 2)*stiffness_rear*state[0])*state[6]/(rotational_inertia*state[4])) + state[6];
   out_2361245923010910943[7] = state[7];
   out_2361245923010910943[8] = state[8];
}
void F_fun(double *state, double dt, double *out_2082951966330113470) {
   out_2082951966330113470[0] = 1;
   out_2082951966330113470[1] = 0;
   out_2082951966330113470[2] = 0;
   out_2082951966330113470[3] = 0;
   out_2082951966330113470[4] = 0;
   out_2082951966330113470[5] = 0;
   out_2082951966330113470[6] = 0;
   out_2082951966330113470[7] = 0;
   out_2082951966330113470[8] = 0;
   out_2082951966330113470[9] = 0;
   out_2082951966330113470[10] = 1;
   out_2082951966330113470[11] = 0;
   out_2082951966330113470[12] = 0;
   out_2082951966330113470[13] = 0;
   out_2082951966330113470[14] = 0;
   out_2082951966330113470[15] = 0;
   out_2082951966330113470[16] = 0;
   out_2082951966330113470[17] = 0;
   out_2082951966330113470[18] = 0;
   out_2082951966330113470[19] = 0;
   out_2082951966330113470[20] = 1;
   out_2082951966330113470[21] = 0;
   out_2082951966330113470[22] = 0;
   out_2082951966330113470[23] = 0;
   out_2082951966330113470[24] = 0;
   out_2082951966330113470[25] = 0;
   out_2082951966330113470[26] = 0;
   out_2082951966330113470[27] = 0;
   out_2082951966330113470[28] = 0;
   out_2082951966330113470[29] = 0;
   out_2082951966330113470[30] = 1;
   out_2082951966330113470[31] = 0;
   out_2082951966330113470[32] = 0;
   out_2082951966330113470[33] = 0;
   out_2082951966330113470[34] = 0;
   out_2082951966330113470[35] = 0;
   out_2082951966330113470[36] = 0;
   out_2082951966330113470[37] = 0;
   out_2082951966330113470[38] = 0;
   out_2082951966330113470[39] = 0;
   out_2082951966330113470[40] = 1;
   out_2082951966330113470[41] = 0;
   out_2082951966330113470[42] = 0;
   out_2082951966330113470[43] = 0;
   out_2082951966330113470[44] = 0;
   out_2082951966330113470[45] = dt*(stiffness_front*(-state[2] - state[3] + state[7])/state[1] + (-stiffness_front - stiffness_rear)*state[5]/state[4] + (-center_to_front*stiffness_front + center_to_rear*stiffness_rear)*state[6]/state[4]);
   out_2082951966330113470[46] = -dt*stiffness_front*(-state[2] - state[3] + state[7])*state[0]/pow(state[1], 2);
   out_2082951966330113470[47] = -dt*stiffness_front*state[0]/state[1];
   out_2082951966330113470[48] = -dt*stiffness_front*state[0]/state[1];
   out_2082951966330113470[49] = dt*(-(-stiffness_front*state[0] - stiffness_rear*state[0])*state[5]/pow(state[4], 2) + (-(-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/pow(state[4], 2) - 1)*state[6]);
   out_2082951966330113470[50] = dt*(-stiffness_front*state[0] - stiffness_rear*state[0])/state[4] + 1;
   out_2082951966330113470[51] = dt*((-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/state[4] - state[4]);
   out_2082951966330113470[52] = dt*stiffness_front*state[0]/state[1];
   out_2082951966330113470[53] = -9.8100000000000005*dt;
   out_2082951966330113470[54] = dt*(center_to_front*stiffness_front*(-state[2] - state[3] + state[7])/(rotational_inertia*state[1]) + (-center_to_front*stiffness_front + center_to_rear*stiffness_rear)*state[5]/(rotational_inertia*state[4]) + (-pow(center_to_front, 2)*stiffness_front - pow(center_to_rear, 2)*stiffness_rear)*state[6]/(rotational_inertia*state[4]));
   out_2082951966330113470[55] = -center_to_front*dt*stiffness_front*(-state[2] - state[3] + state[7])*state[0]/(rotational_inertia*pow(state[1], 2));
   out_2082951966330113470[56] = -center_to_front*dt*stiffness_front*state[0]/(rotational_inertia*state[1]);
   out_2082951966330113470[57] = -center_to_front*dt*stiffness_front*state[0]/(rotational_inertia*state[1]);
   out_2082951966330113470[58] = dt*(-(-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])*state[5]/(rotational_inertia*pow(state[4], 2)) - (-pow(center_to_front, 2)*stiffness_front*state[0] - pow(center_to_rear, 2)*stiffness_rear*state[0])*state[6]/(rotational_inertia*pow(state[4], 2)));
   out_2082951966330113470[59] = dt*(-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/(rotational_inertia*state[4]);
   out_2082951966330113470[60] = dt*(-pow(center_to_front, 2)*stiffness_front*state[0] - pow(center_to_rear, 2)*stiffness_rear*state[0])/(rotational_inertia*state[4]) + 1;
   out_2082951966330113470[61] = center_to_front*dt*stiffness_front*state[0]/(rotational_inertia*state[1]);
   out_2082951966330113470[62] = 0;
   out_2082951966330113470[63] = 0;
   out_2082951966330113470[64] = 0;
   out_2082951966330113470[65] = 0;
   out_2082951966330113470[66] = 0;
   out_2082951966330113470[67] = 0;
   out_2082951966330113470[68] = 0;
   out_2082951966330113470[69] = 0;
   out_2082951966330113470[70] = 1;
   out_2082951966330113470[71] = 0;
   out_2082951966330113470[72] = 0;
   out_2082951966330113470[73] = 0;
   out_2082951966330113470[74] = 0;
   out_2082951966330113470[75] = 0;
   out_2082951966330113470[76] = 0;
   out_2082951966330113470[77] = 0;
   out_2082951966330113470[78] = 0;
   out_2082951966330113470[79] = 0;
   out_2082951966330113470[80] = 1;
}
void h_25(double *state, double *unused, double *out_4981784325141681325) {
   out_4981784325141681325[0] = state[6];
}
void H_25(double *state, double *unused, double *out_2134682493404196915) {
   out_2134682493404196915[0] = 0;
   out_2134682493404196915[1] = 0;
   out_2134682493404196915[2] = 0;
   out_2134682493404196915[3] = 0;
   out_2134682493404196915[4] = 0;
   out_2134682493404196915[5] = 0;
   out_2134682493404196915[6] = 1;
   out_2134682493404196915[7] = 0;
   out_2134682493404196915[8] = 0;
}
void h_24(double *state, double *unused, double *out_6112547755255962303) {
   out_6112547755255962303[0] = state[4];
   out_6112547755255962303[1] = state[5];
}
void H_24(double *state, double *unused, double *out_4311896917011346888) {
   out_4311896917011346888[0] = 0;
   out_4311896917011346888[1] = 0;
   out_4311896917011346888[2] = 0;
   out_4311896917011346888[3] = 0;
   out_4311896917011346888[4] = 1;
   out_4311896917011346888[5] = 0;
   out_4311896917011346888[6] = 0;
   out_4311896917011346888[7] = 0;
   out_4311896917011346888[8] = 0;
   out_4311896917011346888[9] = 0;
   out_4311896917011346888[10] = 0;
   out_4311896917011346888[11] = 0;
   out_4311896917011346888[12] = 0;
   out_4311896917011346888[13] = 0;
   out_4311896917011346888[14] = 1;
   out_4311896917011346888[15] = 0;
   out_4311896917011346888[16] = 0;
   out_4311896917011346888[17] = 0;
}
void h_30(double *state, double *unused, double *out_4825082271849328407) {
   out_4825082271849328407[0] = state[4];
}
void H_30(double *state, double *unused, double *out_2393013836723411283) {
   out_2393013836723411283[0] = 0;
   out_2393013836723411283[1] = 0;
   out_2393013836723411283[2] = 0;
   out_2393013836723411283[3] = 0;
   out_2393013836723411283[4] = 1;
   out_2393013836723411283[5] = 0;
   out_2393013836723411283[6] = 0;
   out_2393013836723411283[7] = 0;
   out_2393013836723411283[8] = 0;
}
void h_26(double *state, double *unused, double *out_3763080409955513001) {
   out_3763080409955513001[0] = state[7];
}
void H_26(double *state, double *unused, double *out_1606820825469859309) {
   out_1606820825469859309[0] = 0;
   out_1606820825469859309[1] = 0;
   out_1606820825469859309[2] = 0;
   out_1606820825469859309[3] = 0;
   out_1606820825469859309[4] = 0;
   out_1606820825469859309[5] = 0;
   out_1606820825469859309[6] = 0;
   out_1606820825469859309[7] = 1;
   out_1606820825469859309[8] = 0;
}
void h_27(double *state, double *unused, double *out_7065918231154021145) {
   out_7065918231154021145[0] = state[3];
}
void H_27(double *state, double *unused, double *out_4567777148523836194) {
   out_4567777148523836194[0] = 0;
   out_4567777148523836194[1] = 0;
   out_4567777148523836194[2] = 0;
   out_4567777148523836194[3] = 1;
   out_4567777148523836194[4] = 0;
   out_4567777148523836194[5] = 0;
   out_4567777148523836194[6] = 0;
   out_4567777148523836194[7] = 0;
   out_4567777148523836194[8] = 0;
}
void h_29(double *state, double *unused, double *out_6305010376423675367) {
   out_6305010376423675367[0] = state[1];
}
void H_29(double *state, double *unused, double *out_1882782492409019099) {
   out_1882782492409019099[0] = 0;
   out_1882782492409019099[1] = 1;
   out_1882782492409019099[2] = 0;
   out_1882782492409019099[3] = 0;
   out_1882782492409019099[4] = 0;
   out_1882782492409019099[5] = 0;
   out_1882782492409019099[6] = 0;
   out_1882782492409019099[7] = 0;
   out_1882782492409019099[8] = 0;
}
void h_28(double *state, double *unused, double *out_3649644941504951129) {
   out_3649644941504951129[0] = state[0];
}
void H_28(double *state, double *unused, double *out_80847779156307152) {
   out_80847779156307152[0] = 1;
   out_80847779156307152[1] = 0;
   out_80847779156307152[2] = 0;
   out_80847779156307152[3] = 0;
   out_80847779156307152[4] = 0;
   out_80847779156307152[5] = 0;
   out_80847779156307152[6] = 0;
   out_80847779156307152[7] = 0;
   out_80847779156307152[8] = 0;
}
void h_31(double *state, double *unused, double *out_1789050901208669611) {
   out_1789050901208669611[0] = state[8];
}
void H_31(double *state, double *unused, double *out_2233028927703210785) {
   out_2233028927703210785[0] = 0;
   out_2233028927703210785[1] = 0;
   out_2233028927703210785[2] = 0;
   out_2233028927703210785[3] = 0;
   out_2233028927703210785[4] = 0;
   out_2233028927703210785[5] = 0;
   out_2233028927703210785[6] = 0;
   out_2233028927703210785[7] = 0;
   out_2233028927703210785[8] = 1;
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
void car_err_fun(double *nom_x, double *delta_x, double *out_2756210142551080538) {
  err_fun(nom_x, delta_x, out_2756210142551080538);
}
void car_inv_err_fun(double *nom_x, double *true_x, double *out_2967808857653233410) {
  inv_err_fun(nom_x, true_x, out_2967808857653233410);
}
void car_H_mod_fun(double *state, double *out_2769009331780467925) {
  H_mod_fun(state, out_2769009331780467925);
}
void car_f_fun(double *state, double dt, double *out_2361245923010910943) {
  f_fun(state,  dt, out_2361245923010910943);
}
void car_F_fun(double *state, double dt, double *out_2082951966330113470) {
  F_fun(state,  dt, out_2082951966330113470);
}
void car_h_25(double *state, double *unused, double *out_4981784325141681325) {
  h_25(state, unused, out_4981784325141681325);
}
void car_H_25(double *state, double *unused, double *out_2134682493404196915) {
  H_25(state, unused, out_2134682493404196915);
}
void car_h_24(double *state, double *unused, double *out_6112547755255962303) {
  h_24(state, unused, out_6112547755255962303);
}
void car_H_24(double *state, double *unused, double *out_4311896917011346888) {
  H_24(state, unused, out_4311896917011346888);
}
void car_h_30(double *state, double *unused, double *out_4825082271849328407) {
  h_30(state, unused, out_4825082271849328407);
}
void car_H_30(double *state, double *unused, double *out_2393013836723411283) {
  H_30(state, unused, out_2393013836723411283);
}
void car_h_26(double *state, double *unused, double *out_3763080409955513001) {
  h_26(state, unused, out_3763080409955513001);
}
void car_H_26(double *state, double *unused, double *out_1606820825469859309) {
  H_26(state, unused, out_1606820825469859309);
}
void car_h_27(double *state, double *unused, double *out_7065918231154021145) {
  h_27(state, unused, out_7065918231154021145);
}
void car_H_27(double *state, double *unused, double *out_4567777148523836194) {
  H_27(state, unused, out_4567777148523836194);
}
void car_h_29(double *state, double *unused, double *out_6305010376423675367) {
  h_29(state, unused, out_6305010376423675367);
}
void car_H_29(double *state, double *unused, double *out_1882782492409019099) {
  H_29(state, unused, out_1882782492409019099);
}
void car_h_28(double *state, double *unused, double *out_3649644941504951129) {
  h_28(state, unused, out_3649644941504951129);
}
void car_H_28(double *state, double *unused, double *out_80847779156307152) {
  H_28(state, unused, out_80847779156307152);
}
void car_h_31(double *state, double *unused, double *out_1789050901208669611) {
  h_31(state, unused, out_1789050901208669611);
}
void car_H_31(double *state, double *unused, double *out_2233028927703210785) {
  H_31(state, unused, out_2233028927703210785);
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

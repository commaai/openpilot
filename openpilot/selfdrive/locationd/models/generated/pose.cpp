#include "pose.h"

namespace {
#define DIM 18
#define EDIM 18
#define MEDIM 18
typedef void (*Hfun)(double *, double *, double *);
const static double MAHA_THRESH_4 = 7.814727903251177;
const static double MAHA_THRESH_10 = 7.814727903251177;
const static double MAHA_THRESH_13 = 7.814727903251177;
const static double MAHA_THRESH_14 = 7.814727903251177;

/******************************************************************************
 *                      Code generated with SymPy 1.14.0                      *
 *                                                                            *
 *              See http://www.sympy.org/ for more information.               *
 *                                                                            *
 *                         This file is part of 'ekf'                         *
 ******************************************************************************/
void err_fun(double *nom_x, double *delta_x, double *out_5343651080990610193) {
   out_5343651080990610193[0] = delta_x[0] + nom_x[0];
   out_5343651080990610193[1] = delta_x[1] + nom_x[1];
   out_5343651080990610193[2] = delta_x[2] + nom_x[2];
   out_5343651080990610193[3] = delta_x[3] + nom_x[3];
   out_5343651080990610193[4] = delta_x[4] + nom_x[4];
   out_5343651080990610193[5] = delta_x[5] + nom_x[5];
   out_5343651080990610193[6] = delta_x[6] + nom_x[6];
   out_5343651080990610193[7] = delta_x[7] + nom_x[7];
   out_5343651080990610193[8] = delta_x[8] + nom_x[8];
   out_5343651080990610193[9] = delta_x[9] + nom_x[9];
   out_5343651080990610193[10] = delta_x[10] + nom_x[10];
   out_5343651080990610193[11] = delta_x[11] + nom_x[11];
   out_5343651080990610193[12] = delta_x[12] + nom_x[12];
   out_5343651080990610193[13] = delta_x[13] + nom_x[13];
   out_5343651080990610193[14] = delta_x[14] + nom_x[14];
   out_5343651080990610193[15] = delta_x[15] + nom_x[15];
   out_5343651080990610193[16] = delta_x[16] + nom_x[16];
   out_5343651080990610193[17] = delta_x[17] + nom_x[17];
}
void inv_err_fun(double *nom_x, double *true_x, double *out_8869058828078296686) {
   out_8869058828078296686[0] = -nom_x[0] + true_x[0];
   out_8869058828078296686[1] = -nom_x[1] + true_x[1];
   out_8869058828078296686[2] = -nom_x[2] + true_x[2];
   out_8869058828078296686[3] = -nom_x[3] + true_x[3];
   out_8869058828078296686[4] = -nom_x[4] + true_x[4];
   out_8869058828078296686[5] = -nom_x[5] + true_x[5];
   out_8869058828078296686[6] = -nom_x[6] + true_x[6];
   out_8869058828078296686[7] = -nom_x[7] + true_x[7];
   out_8869058828078296686[8] = -nom_x[8] + true_x[8];
   out_8869058828078296686[9] = -nom_x[9] + true_x[9];
   out_8869058828078296686[10] = -nom_x[10] + true_x[10];
   out_8869058828078296686[11] = -nom_x[11] + true_x[11];
   out_8869058828078296686[12] = -nom_x[12] + true_x[12];
   out_8869058828078296686[13] = -nom_x[13] + true_x[13];
   out_8869058828078296686[14] = -nom_x[14] + true_x[14];
   out_8869058828078296686[15] = -nom_x[15] + true_x[15];
   out_8869058828078296686[16] = -nom_x[16] + true_x[16];
   out_8869058828078296686[17] = -nom_x[17] + true_x[17];
}
void H_mod_fun(double *state, double *out_738745852304068105) {
   out_738745852304068105[0] = 1.0;
   out_738745852304068105[1] = 0.0;
   out_738745852304068105[2] = 0.0;
   out_738745852304068105[3] = 0.0;
   out_738745852304068105[4] = 0.0;
   out_738745852304068105[5] = 0.0;
   out_738745852304068105[6] = 0.0;
   out_738745852304068105[7] = 0.0;
   out_738745852304068105[8] = 0.0;
   out_738745852304068105[9] = 0.0;
   out_738745852304068105[10] = 0.0;
   out_738745852304068105[11] = 0.0;
   out_738745852304068105[12] = 0.0;
   out_738745852304068105[13] = 0.0;
   out_738745852304068105[14] = 0.0;
   out_738745852304068105[15] = 0.0;
   out_738745852304068105[16] = 0.0;
   out_738745852304068105[17] = 0.0;
   out_738745852304068105[18] = 0.0;
   out_738745852304068105[19] = 1.0;
   out_738745852304068105[20] = 0.0;
   out_738745852304068105[21] = 0.0;
   out_738745852304068105[22] = 0.0;
   out_738745852304068105[23] = 0.0;
   out_738745852304068105[24] = 0.0;
   out_738745852304068105[25] = 0.0;
   out_738745852304068105[26] = 0.0;
   out_738745852304068105[27] = 0.0;
   out_738745852304068105[28] = 0.0;
   out_738745852304068105[29] = 0.0;
   out_738745852304068105[30] = 0.0;
   out_738745852304068105[31] = 0.0;
   out_738745852304068105[32] = 0.0;
   out_738745852304068105[33] = 0.0;
   out_738745852304068105[34] = 0.0;
   out_738745852304068105[35] = 0.0;
   out_738745852304068105[36] = 0.0;
   out_738745852304068105[37] = 0.0;
   out_738745852304068105[38] = 1.0;
   out_738745852304068105[39] = 0.0;
   out_738745852304068105[40] = 0.0;
   out_738745852304068105[41] = 0.0;
   out_738745852304068105[42] = 0.0;
   out_738745852304068105[43] = 0.0;
   out_738745852304068105[44] = 0.0;
   out_738745852304068105[45] = 0.0;
   out_738745852304068105[46] = 0.0;
   out_738745852304068105[47] = 0.0;
   out_738745852304068105[48] = 0.0;
   out_738745852304068105[49] = 0.0;
   out_738745852304068105[50] = 0.0;
   out_738745852304068105[51] = 0.0;
   out_738745852304068105[52] = 0.0;
   out_738745852304068105[53] = 0.0;
   out_738745852304068105[54] = 0.0;
   out_738745852304068105[55] = 0.0;
   out_738745852304068105[56] = 0.0;
   out_738745852304068105[57] = 1.0;
   out_738745852304068105[58] = 0.0;
   out_738745852304068105[59] = 0.0;
   out_738745852304068105[60] = 0.0;
   out_738745852304068105[61] = 0.0;
   out_738745852304068105[62] = 0.0;
   out_738745852304068105[63] = 0.0;
   out_738745852304068105[64] = 0.0;
   out_738745852304068105[65] = 0.0;
   out_738745852304068105[66] = 0.0;
   out_738745852304068105[67] = 0.0;
   out_738745852304068105[68] = 0.0;
   out_738745852304068105[69] = 0.0;
   out_738745852304068105[70] = 0.0;
   out_738745852304068105[71] = 0.0;
   out_738745852304068105[72] = 0.0;
   out_738745852304068105[73] = 0.0;
   out_738745852304068105[74] = 0.0;
   out_738745852304068105[75] = 0.0;
   out_738745852304068105[76] = 1.0;
   out_738745852304068105[77] = 0.0;
   out_738745852304068105[78] = 0.0;
   out_738745852304068105[79] = 0.0;
   out_738745852304068105[80] = 0.0;
   out_738745852304068105[81] = 0.0;
   out_738745852304068105[82] = 0.0;
   out_738745852304068105[83] = 0.0;
   out_738745852304068105[84] = 0.0;
   out_738745852304068105[85] = 0.0;
   out_738745852304068105[86] = 0.0;
   out_738745852304068105[87] = 0.0;
   out_738745852304068105[88] = 0.0;
   out_738745852304068105[89] = 0.0;
   out_738745852304068105[90] = 0.0;
   out_738745852304068105[91] = 0.0;
   out_738745852304068105[92] = 0.0;
   out_738745852304068105[93] = 0.0;
   out_738745852304068105[94] = 0.0;
   out_738745852304068105[95] = 1.0;
   out_738745852304068105[96] = 0.0;
   out_738745852304068105[97] = 0.0;
   out_738745852304068105[98] = 0.0;
   out_738745852304068105[99] = 0.0;
   out_738745852304068105[100] = 0.0;
   out_738745852304068105[101] = 0.0;
   out_738745852304068105[102] = 0.0;
   out_738745852304068105[103] = 0.0;
   out_738745852304068105[104] = 0.0;
   out_738745852304068105[105] = 0.0;
   out_738745852304068105[106] = 0.0;
   out_738745852304068105[107] = 0.0;
   out_738745852304068105[108] = 0.0;
   out_738745852304068105[109] = 0.0;
   out_738745852304068105[110] = 0.0;
   out_738745852304068105[111] = 0.0;
   out_738745852304068105[112] = 0.0;
   out_738745852304068105[113] = 0.0;
   out_738745852304068105[114] = 1.0;
   out_738745852304068105[115] = 0.0;
   out_738745852304068105[116] = 0.0;
   out_738745852304068105[117] = 0.0;
   out_738745852304068105[118] = 0.0;
   out_738745852304068105[119] = 0.0;
   out_738745852304068105[120] = 0.0;
   out_738745852304068105[121] = 0.0;
   out_738745852304068105[122] = 0.0;
   out_738745852304068105[123] = 0.0;
   out_738745852304068105[124] = 0.0;
   out_738745852304068105[125] = 0.0;
   out_738745852304068105[126] = 0.0;
   out_738745852304068105[127] = 0.0;
   out_738745852304068105[128] = 0.0;
   out_738745852304068105[129] = 0.0;
   out_738745852304068105[130] = 0.0;
   out_738745852304068105[131] = 0.0;
   out_738745852304068105[132] = 0.0;
   out_738745852304068105[133] = 1.0;
   out_738745852304068105[134] = 0.0;
   out_738745852304068105[135] = 0.0;
   out_738745852304068105[136] = 0.0;
   out_738745852304068105[137] = 0.0;
   out_738745852304068105[138] = 0.0;
   out_738745852304068105[139] = 0.0;
   out_738745852304068105[140] = 0.0;
   out_738745852304068105[141] = 0.0;
   out_738745852304068105[142] = 0.0;
   out_738745852304068105[143] = 0.0;
   out_738745852304068105[144] = 0.0;
   out_738745852304068105[145] = 0.0;
   out_738745852304068105[146] = 0.0;
   out_738745852304068105[147] = 0.0;
   out_738745852304068105[148] = 0.0;
   out_738745852304068105[149] = 0.0;
   out_738745852304068105[150] = 0.0;
   out_738745852304068105[151] = 0.0;
   out_738745852304068105[152] = 1.0;
   out_738745852304068105[153] = 0.0;
   out_738745852304068105[154] = 0.0;
   out_738745852304068105[155] = 0.0;
   out_738745852304068105[156] = 0.0;
   out_738745852304068105[157] = 0.0;
   out_738745852304068105[158] = 0.0;
   out_738745852304068105[159] = 0.0;
   out_738745852304068105[160] = 0.0;
   out_738745852304068105[161] = 0.0;
   out_738745852304068105[162] = 0.0;
   out_738745852304068105[163] = 0.0;
   out_738745852304068105[164] = 0.0;
   out_738745852304068105[165] = 0.0;
   out_738745852304068105[166] = 0.0;
   out_738745852304068105[167] = 0.0;
   out_738745852304068105[168] = 0.0;
   out_738745852304068105[169] = 0.0;
   out_738745852304068105[170] = 0.0;
   out_738745852304068105[171] = 1.0;
   out_738745852304068105[172] = 0.0;
   out_738745852304068105[173] = 0.0;
   out_738745852304068105[174] = 0.0;
   out_738745852304068105[175] = 0.0;
   out_738745852304068105[176] = 0.0;
   out_738745852304068105[177] = 0.0;
   out_738745852304068105[178] = 0.0;
   out_738745852304068105[179] = 0.0;
   out_738745852304068105[180] = 0.0;
   out_738745852304068105[181] = 0.0;
   out_738745852304068105[182] = 0.0;
   out_738745852304068105[183] = 0.0;
   out_738745852304068105[184] = 0.0;
   out_738745852304068105[185] = 0.0;
   out_738745852304068105[186] = 0.0;
   out_738745852304068105[187] = 0.0;
   out_738745852304068105[188] = 0.0;
   out_738745852304068105[189] = 0.0;
   out_738745852304068105[190] = 1.0;
   out_738745852304068105[191] = 0.0;
   out_738745852304068105[192] = 0.0;
   out_738745852304068105[193] = 0.0;
   out_738745852304068105[194] = 0.0;
   out_738745852304068105[195] = 0.0;
   out_738745852304068105[196] = 0.0;
   out_738745852304068105[197] = 0.0;
   out_738745852304068105[198] = 0.0;
   out_738745852304068105[199] = 0.0;
   out_738745852304068105[200] = 0.0;
   out_738745852304068105[201] = 0.0;
   out_738745852304068105[202] = 0.0;
   out_738745852304068105[203] = 0.0;
   out_738745852304068105[204] = 0.0;
   out_738745852304068105[205] = 0.0;
   out_738745852304068105[206] = 0.0;
   out_738745852304068105[207] = 0.0;
   out_738745852304068105[208] = 0.0;
   out_738745852304068105[209] = 1.0;
   out_738745852304068105[210] = 0.0;
   out_738745852304068105[211] = 0.0;
   out_738745852304068105[212] = 0.0;
   out_738745852304068105[213] = 0.0;
   out_738745852304068105[214] = 0.0;
   out_738745852304068105[215] = 0.0;
   out_738745852304068105[216] = 0.0;
   out_738745852304068105[217] = 0.0;
   out_738745852304068105[218] = 0.0;
   out_738745852304068105[219] = 0.0;
   out_738745852304068105[220] = 0.0;
   out_738745852304068105[221] = 0.0;
   out_738745852304068105[222] = 0.0;
   out_738745852304068105[223] = 0.0;
   out_738745852304068105[224] = 0.0;
   out_738745852304068105[225] = 0.0;
   out_738745852304068105[226] = 0.0;
   out_738745852304068105[227] = 0.0;
   out_738745852304068105[228] = 1.0;
   out_738745852304068105[229] = 0.0;
   out_738745852304068105[230] = 0.0;
   out_738745852304068105[231] = 0.0;
   out_738745852304068105[232] = 0.0;
   out_738745852304068105[233] = 0.0;
   out_738745852304068105[234] = 0.0;
   out_738745852304068105[235] = 0.0;
   out_738745852304068105[236] = 0.0;
   out_738745852304068105[237] = 0.0;
   out_738745852304068105[238] = 0.0;
   out_738745852304068105[239] = 0.0;
   out_738745852304068105[240] = 0.0;
   out_738745852304068105[241] = 0.0;
   out_738745852304068105[242] = 0.0;
   out_738745852304068105[243] = 0.0;
   out_738745852304068105[244] = 0.0;
   out_738745852304068105[245] = 0.0;
   out_738745852304068105[246] = 0.0;
   out_738745852304068105[247] = 1.0;
   out_738745852304068105[248] = 0.0;
   out_738745852304068105[249] = 0.0;
   out_738745852304068105[250] = 0.0;
   out_738745852304068105[251] = 0.0;
   out_738745852304068105[252] = 0.0;
   out_738745852304068105[253] = 0.0;
   out_738745852304068105[254] = 0.0;
   out_738745852304068105[255] = 0.0;
   out_738745852304068105[256] = 0.0;
   out_738745852304068105[257] = 0.0;
   out_738745852304068105[258] = 0.0;
   out_738745852304068105[259] = 0.0;
   out_738745852304068105[260] = 0.0;
   out_738745852304068105[261] = 0.0;
   out_738745852304068105[262] = 0.0;
   out_738745852304068105[263] = 0.0;
   out_738745852304068105[264] = 0.0;
   out_738745852304068105[265] = 0.0;
   out_738745852304068105[266] = 1.0;
   out_738745852304068105[267] = 0.0;
   out_738745852304068105[268] = 0.0;
   out_738745852304068105[269] = 0.0;
   out_738745852304068105[270] = 0.0;
   out_738745852304068105[271] = 0.0;
   out_738745852304068105[272] = 0.0;
   out_738745852304068105[273] = 0.0;
   out_738745852304068105[274] = 0.0;
   out_738745852304068105[275] = 0.0;
   out_738745852304068105[276] = 0.0;
   out_738745852304068105[277] = 0.0;
   out_738745852304068105[278] = 0.0;
   out_738745852304068105[279] = 0.0;
   out_738745852304068105[280] = 0.0;
   out_738745852304068105[281] = 0.0;
   out_738745852304068105[282] = 0.0;
   out_738745852304068105[283] = 0.0;
   out_738745852304068105[284] = 0.0;
   out_738745852304068105[285] = 1.0;
   out_738745852304068105[286] = 0.0;
   out_738745852304068105[287] = 0.0;
   out_738745852304068105[288] = 0.0;
   out_738745852304068105[289] = 0.0;
   out_738745852304068105[290] = 0.0;
   out_738745852304068105[291] = 0.0;
   out_738745852304068105[292] = 0.0;
   out_738745852304068105[293] = 0.0;
   out_738745852304068105[294] = 0.0;
   out_738745852304068105[295] = 0.0;
   out_738745852304068105[296] = 0.0;
   out_738745852304068105[297] = 0.0;
   out_738745852304068105[298] = 0.0;
   out_738745852304068105[299] = 0.0;
   out_738745852304068105[300] = 0.0;
   out_738745852304068105[301] = 0.0;
   out_738745852304068105[302] = 0.0;
   out_738745852304068105[303] = 0.0;
   out_738745852304068105[304] = 1.0;
   out_738745852304068105[305] = 0.0;
   out_738745852304068105[306] = 0.0;
   out_738745852304068105[307] = 0.0;
   out_738745852304068105[308] = 0.0;
   out_738745852304068105[309] = 0.0;
   out_738745852304068105[310] = 0.0;
   out_738745852304068105[311] = 0.0;
   out_738745852304068105[312] = 0.0;
   out_738745852304068105[313] = 0.0;
   out_738745852304068105[314] = 0.0;
   out_738745852304068105[315] = 0.0;
   out_738745852304068105[316] = 0.0;
   out_738745852304068105[317] = 0.0;
   out_738745852304068105[318] = 0.0;
   out_738745852304068105[319] = 0.0;
   out_738745852304068105[320] = 0.0;
   out_738745852304068105[321] = 0.0;
   out_738745852304068105[322] = 0.0;
   out_738745852304068105[323] = 1.0;
}
void f_fun(double *state, double dt, double *out_374064468631807145) {
   out_374064468631807145[0] = atan2((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), -(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]));
   out_374064468631807145[1] = asin(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]));
   out_374064468631807145[2] = atan2(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), -(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]));
   out_374064468631807145[3] = dt*state[12] + state[3];
   out_374064468631807145[4] = dt*state[13] + state[4];
   out_374064468631807145[5] = dt*state[14] + state[5];
   out_374064468631807145[6] = state[6];
   out_374064468631807145[7] = state[7];
   out_374064468631807145[8] = state[8];
   out_374064468631807145[9] = state[9];
   out_374064468631807145[10] = state[10];
   out_374064468631807145[11] = state[11];
   out_374064468631807145[12] = state[12];
   out_374064468631807145[13] = state[13];
   out_374064468631807145[14] = state[14];
   out_374064468631807145[15] = state[15];
   out_374064468631807145[16] = state[16];
   out_374064468631807145[17] = state[17];
}
void F_fun(double *state, double dt, double *out_1506154426989793831) {
   out_1506154426989793831[0] = ((-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*cos(state[0])*cos(state[1]) - sin(state[0])*cos(dt*state[6])*cos(dt*state[7])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + ((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*cos(state[0])*cos(state[1]) - sin(dt*state[6])*sin(state[0])*cos(dt*state[7])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_1506154426989793831[1] = ((-sin(dt*state[6])*sin(dt*state[8]) - sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*cos(state[1]) - (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*sin(state[1]) - sin(state[1])*cos(dt*state[6])*cos(dt*state[7])*cos(state[0]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*sin(state[1]) + (-sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) + sin(dt*state[8])*cos(dt*state[6]))*cos(state[1]) - sin(dt*state[6])*sin(state[1])*cos(dt*state[7])*cos(state[0]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_1506154426989793831[2] = 0;
   out_1506154426989793831[3] = 0;
   out_1506154426989793831[4] = 0;
   out_1506154426989793831[5] = 0;
   out_1506154426989793831[6] = (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(dt*cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*sin(dt*state[8]) - dt*sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-dt*sin(dt*state[6])*cos(dt*state[8]) + dt*sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) - dt*cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (dt*sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_1506154426989793831[7] = (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[6])*sin(dt*state[7])*cos(state[0])*cos(state[1]) + dt*sin(dt*state[6])*sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) - dt*sin(dt*state[6])*sin(state[1])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[7])*cos(dt*state[6])*cos(state[0])*cos(state[1]) + dt*sin(dt*state[8])*sin(state[0])*cos(dt*state[6])*cos(dt*state[7])*cos(state[1]) - dt*sin(state[1])*cos(dt*state[6])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_1506154426989793831[8] = ((dt*sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + dt*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (dt*sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + ((dt*sin(dt*state[6])*sin(dt*state[8]) + dt*sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*cos(dt*state[8]) + dt*sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_1506154426989793831[9] = 0;
   out_1506154426989793831[10] = 0;
   out_1506154426989793831[11] = 0;
   out_1506154426989793831[12] = 0;
   out_1506154426989793831[13] = 0;
   out_1506154426989793831[14] = 0;
   out_1506154426989793831[15] = 0;
   out_1506154426989793831[16] = 0;
   out_1506154426989793831[17] = 0;
   out_1506154426989793831[18] = (-sin(dt*state[7])*sin(state[0])*cos(state[1]) - sin(dt*state[8])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_1506154426989793831[19] = (-sin(dt*state[7])*sin(state[1])*cos(state[0]) + sin(dt*state[8])*sin(state[0])*sin(state[1])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_1506154426989793831[20] = 0;
   out_1506154426989793831[21] = 0;
   out_1506154426989793831[22] = 0;
   out_1506154426989793831[23] = 0;
   out_1506154426989793831[24] = 0;
   out_1506154426989793831[25] = (dt*sin(dt*state[7])*sin(dt*state[8])*sin(state[0])*cos(state[1]) - dt*sin(dt*state[7])*sin(state[1])*cos(dt*state[8]) + dt*cos(dt*state[7])*cos(state[0])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_1506154426989793831[26] = (-dt*sin(dt*state[8])*sin(state[1])*cos(dt*state[7]) - dt*sin(state[0])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_1506154426989793831[27] = 0;
   out_1506154426989793831[28] = 0;
   out_1506154426989793831[29] = 0;
   out_1506154426989793831[30] = 0;
   out_1506154426989793831[31] = 0;
   out_1506154426989793831[32] = 0;
   out_1506154426989793831[33] = 0;
   out_1506154426989793831[34] = 0;
   out_1506154426989793831[35] = 0;
   out_1506154426989793831[36] = ((sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[7]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[7]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_1506154426989793831[37] = (-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(-sin(dt*state[7])*sin(state[2])*cos(state[0])*cos(state[1]) + sin(dt*state[8])*sin(state[0])*sin(state[2])*cos(dt*state[7])*cos(state[1]) - sin(state[1])*sin(state[2])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*(-sin(dt*state[7])*cos(state[0])*cos(state[1])*cos(state[2]) + sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1])*cos(state[2]) - sin(state[1])*cos(dt*state[7])*cos(dt*state[8])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_1506154426989793831[38] = ((-sin(state[0])*sin(state[2]) - sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (-sin(state[0])*sin(state[1])*sin(state[2]) - cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_1506154426989793831[39] = 0;
   out_1506154426989793831[40] = 0;
   out_1506154426989793831[41] = 0;
   out_1506154426989793831[42] = 0;
   out_1506154426989793831[43] = (-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(dt*(sin(state[0])*cos(state[2]) - sin(state[1])*sin(state[2])*cos(state[0]))*cos(dt*state[7]) - dt*(sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[7])*sin(dt*state[8]) - dt*sin(dt*state[7])*sin(state[2])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*(dt*(-sin(state[0])*sin(state[2]) - sin(state[1])*cos(state[0])*cos(state[2]))*cos(dt*state[7]) - dt*(sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[7])*sin(dt*state[8]) - dt*sin(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_1506154426989793831[44] = (dt*(sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*cos(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*sin(state[2])*cos(dt*state[7])*cos(state[1]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + (dt*(sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*cos(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[7])*cos(state[1])*cos(state[2]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_1506154426989793831[45] = 0;
   out_1506154426989793831[46] = 0;
   out_1506154426989793831[47] = 0;
   out_1506154426989793831[48] = 0;
   out_1506154426989793831[49] = 0;
   out_1506154426989793831[50] = 0;
   out_1506154426989793831[51] = 0;
   out_1506154426989793831[52] = 0;
   out_1506154426989793831[53] = 0;
   out_1506154426989793831[54] = 0;
   out_1506154426989793831[55] = 0;
   out_1506154426989793831[56] = 0;
   out_1506154426989793831[57] = 1;
   out_1506154426989793831[58] = 0;
   out_1506154426989793831[59] = 0;
   out_1506154426989793831[60] = 0;
   out_1506154426989793831[61] = 0;
   out_1506154426989793831[62] = 0;
   out_1506154426989793831[63] = 0;
   out_1506154426989793831[64] = 0;
   out_1506154426989793831[65] = 0;
   out_1506154426989793831[66] = dt;
   out_1506154426989793831[67] = 0;
   out_1506154426989793831[68] = 0;
   out_1506154426989793831[69] = 0;
   out_1506154426989793831[70] = 0;
   out_1506154426989793831[71] = 0;
   out_1506154426989793831[72] = 0;
   out_1506154426989793831[73] = 0;
   out_1506154426989793831[74] = 0;
   out_1506154426989793831[75] = 0;
   out_1506154426989793831[76] = 1;
   out_1506154426989793831[77] = 0;
   out_1506154426989793831[78] = 0;
   out_1506154426989793831[79] = 0;
   out_1506154426989793831[80] = 0;
   out_1506154426989793831[81] = 0;
   out_1506154426989793831[82] = 0;
   out_1506154426989793831[83] = 0;
   out_1506154426989793831[84] = 0;
   out_1506154426989793831[85] = dt;
   out_1506154426989793831[86] = 0;
   out_1506154426989793831[87] = 0;
   out_1506154426989793831[88] = 0;
   out_1506154426989793831[89] = 0;
   out_1506154426989793831[90] = 0;
   out_1506154426989793831[91] = 0;
   out_1506154426989793831[92] = 0;
   out_1506154426989793831[93] = 0;
   out_1506154426989793831[94] = 0;
   out_1506154426989793831[95] = 1;
   out_1506154426989793831[96] = 0;
   out_1506154426989793831[97] = 0;
   out_1506154426989793831[98] = 0;
   out_1506154426989793831[99] = 0;
   out_1506154426989793831[100] = 0;
   out_1506154426989793831[101] = 0;
   out_1506154426989793831[102] = 0;
   out_1506154426989793831[103] = 0;
   out_1506154426989793831[104] = dt;
   out_1506154426989793831[105] = 0;
   out_1506154426989793831[106] = 0;
   out_1506154426989793831[107] = 0;
   out_1506154426989793831[108] = 0;
   out_1506154426989793831[109] = 0;
   out_1506154426989793831[110] = 0;
   out_1506154426989793831[111] = 0;
   out_1506154426989793831[112] = 0;
   out_1506154426989793831[113] = 0;
   out_1506154426989793831[114] = 1;
   out_1506154426989793831[115] = 0;
   out_1506154426989793831[116] = 0;
   out_1506154426989793831[117] = 0;
   out_1506154426989793831[118] = 0;
   out_1506154426989793831[119] = 0;
   out_1506154426989793831[120] = 0;
   out_1506154426989793831[121] = 0;
   out_1506154426989793831[122] = 0;
   out_1506154426989793831[123] = 0;
   out_1506154426989793831[124] = 0;
   out_1506154426989793831[125] = 0;
   out_1506154426989793831[126] = 0;
   out_1506154426989793831[127] = 0;
   out_1506154426989793831[128] = 0;
   out_1506154426989793831[129] = 0;
   out_1506154426989793831[130] = 0;
   out_1506154426989793831[131] = 0;
   out_1506154426989793831[132] = 0;
   out_1506154426989793831[133] = 1;
   out_1506154426989793831[134] = 0;
   out_1506154426989793831[135] = 0;
   out_1506154426989793831[136] = 0;
   out_1506154426989793831[137] = 0;
   out_1506154426989793831[138] = 0;
   out_1506154426989793831[139] = 0;
   out_1506154426989793831[140] = 0;
   out_1506154426989793831[141] = 0;
   out_1506154426989793831[142] = 0;
   out_1506154426989793831[143] = 0;
   out_1506154426989793831[144] = 0;
   out_1506154426989793831[145] = 0;
   out_1506154426989793831[146] = 0;
   out_1506154426989793831[147] = 0;
   out_1506154426989793831[148] = 0;
   out_1506154426989793831[149] = 0;
   out_1506154426989793831[150] = 0;
   out_1506154426989793831[151] = 0;
   out_1506154426989793831[152] = 1;
   out_1506154426989793831[153] = 0;
   out_1506154426989793831[154] = 0;
   out_1506154426989793831[155] = 0;
   out_1506154426989793831[156] = 0;
   out_1506154426989793831[157] = 0;
   out_1506154426989793831[158] = 0;
   out_1506154426989793831[159] = 0;
   out_1506154426989793831[160] = 0;
   out_1506154426989793831[161] = 0;
   out_1506154426989793831[162] = 0;
   out_1506154426989793831[163] = 0;
   out_1506154426989793831[164] = 0;
   out_1506154426989793831[165] = 0;
   out_1506154426989793831[166] = 0;
   out_1506154426989793831[167] = 0;
   out_1506154426989793831[168] = 0;
   out_1506154426989793831[169] = 0;
   out_1506154426989793831[170] = 0;
   out_1506154426989793831[171] = 1;
   out_1506154426989793831[172] = 0;
   out_1506154426989793831[173] = 0;
   out_1506154426989793831[174] = 0;
   out_1506154426989793831[175] = 0;
   out_1506154426989793831[176] = 0;
   out_1506154426989793831[177] = 0;
   out_1506154426989793831[178] = 0;
   out_1506154426989793831[179] = 0;
   out_1506154426989793831[180] = 0;
   out_1506154426989793831[181] = 0;
   out_1506154426989793831[182] = 0;
   out_1506154426989793831[183] = 0;
   out_1506154426989793831[184] = 0;
   out_1506154426989793831[185] = 0;
   out_1506154426989793831[186] = 0;
   out_1506154426989793831[187] = 0;
   out_1506154426989793831[188] = 0;
   out_1506154426989793831[189] = 0;
   out_1506154426989793831[190] = 1;
   out_1506154426989793831[191] = 0;
   out_1506154426989793831[192] = 0;
   out_1506154426989793831[193] = 0;
   out_1506154426989793831[194] = 0;
   out_1506154426989793831[195] = 0;
   out_1506154426989793831[196] = 0;
   out_1506154426989793831[197] = 0;
   out_1506154426989793831[198] = 0;
   out_1506154426989793831[199] = 0;
   out_1506154426989793831[200] = 0;
   out_1506154426989793831[201] = 0;
   out_1506154426989793831[202] = 0;
   out_1506154426989793831[203] = 0;
   out_1506154426989793831[204] = 0;
   out_1506154426989793831[205] = 0;
   out_1506154426989793831[206] = 0;
   out_1506154426989793831[207] = 0;
   out_1506154426989793831[208] = 0;
   out_1506154426989793831[209] = 1;
   out_1506154426989793831[210] = 0;
   out_1506154426989793831[211] = 0;
   out_1506154426989793831[212] = 0;
   out_1506154426989793831[213] = 0;
   out_1506154426989793831[214] = 0;
   out_1506154426989793831[215] = 0;
   out_1506154426989793831[216] = 0;
   out_1506154426989793831[217] = 0;
   out_1506154426989793831[218] = 0;
   out_1506154426989793831[219] = 0;
   out_1506154426989793831[220] = 0;
   out_1506154426989793831[221] = 0;
   out_1506154426989793831[222] = 0;
   out_1506154426989793831[223] = 0;
   out_1506154426989793831[224] = 0;
   out_1506154426989793831[225] = 0;
   out_1506154426989793831[226] = 0;
   out_1506154426989793831[227] = 0;
   out_1506154426989793831[228] = 1;
   out_1506154426989793831[229] = 0;
   out_1506154426989793831[230] = 0;
   out_1506154426989793831[231] = 0;
   out_1506154426989793831[232] = 0;
   out_1506154426989793831[233] = 0;
   out_1506154426989793831[234] = 0;
   out_1506154426989793831[235] = 0;
   out_1506154426989793831[236] = 0;
   out_1506154426989793831[237] = 0;
   out_1506154426989793831[238] = 0;
   out_1506154426989793831[239] = 0;
   out_1506154426989793831[240] = 0;
   out_1506154426989793831[241] = 0;
   out_1506154426989793831[242] = 0;
   out_1506154426989793831[243] = 0;
   out_1506154426989793831[244] = 0;
   out_1506154426989793831[245] = 0;
   out_1506154426989793831[246] = 0;
   out_1506154426989793831[247] = 1;
   out_1506154426989793831[248] = 0;
   out_1506154426989793831[249] = 0;
   out_1506154426989793831[250] = 0;
   out_1506154426989793831[251] = 0;
   out_1506154426989793831[252] = 0;
   out_1506154426989793831[253] = 0;
   out_1506154426989793831[254] = 0;
   out_1506154426989793831[255] = 0;
   out_1506154426989793831[256] = 0;
   out_1506154426989793831[257] = 0;
   out_1506154426989793831[258] = 0;
   out_1506154426989793831[259] = 0;
   out_1506154426989793831[260] = 0;
   out_1506154426989793831[261] = 0;
   out_1506154426989793831[262] = 0;
   out_1506154426989793831[263] = 0;
   out_1506154426989793831[264] = 0;
   out_1506154426989793831[265] = 0;
   out_1506154426989793831[266] = 1;
   out_1506154426989793831[267] = 0;
   out_1506154426989793831[268] = 0;
   out_1506154426989793831[269] = 0;
   out_1506154426989793831[270] = 0;
   out_1506154426989793831[271] = 0;
   out_1506154426989793831[272] = 0;
   out_1506154426989793831[273] = 0;
   out_1506154426989793831[274] = 0;
   out_1506154426989793831[275] = 0;
   out_1506154426989793831[276] = 0;
   out_1506154426989793831[277] = 0;
   out_1506154426989793831[278] = 0;
   out_1506154426989793831[279] = 0;
   out_1506154426989793831[280] = 0;
   out_1506154426989793831[281] = 0;
   out_1506154426989793831[282] = 0;
   out_1506154426989793831[283] = 0;
   out_1506154426989793831[284] = 0;
   out_1506154426989793831[285] = 1;
   out_1506154426989793831[286] = 0;
   out_1506154426989793831[287] = 0;
   out_1506154426989793831[288] = 0;
   out_1506154426989793831[289] = 0;
   out_1506154426989793831[290] = 0;
   out_1506154426989793831[291] = 0;
   out_1506154426989793831[292] = 0;
   out_1506154426989793831[293] = 0;
   out_1506154426989793831[294] = 0;
   out_1506154426989793831[295] = 0;
   out_1506154426989793831[296] = 0;
   out_1506154426989793831[297] = 0;
   out_1506154426989793831[298] = 0;
   out_1506154426989793831[299] = 0;
   out_1506154426989793831[300] = 0;
   out_1506154426989793831[301] = 0;
   out_1506154426989793831[302] = 0;
   out_1506154426989793831[303] = 0;
   out_1506154426989793831[304] = 1;
   out_1506154426989793831[305] = 0;
   out_1506154426989793831[306] = 0;
   out_1506154426989793831[307] = 0;
   out_1506154426989793831[308] = 0;
   out_1506154426989793831[309] = 0;
   out_1506154426989793831[310] = 0;
   out_1506154426989793831[311] = 0;
   out_1506154426989793831[312] = 0;
   out_1506154426989793831[313] = 0;
   out_1506154426989793831[314] = 0;
   out_1506154426989793831[315] = 0;
   out_1506154426989793831[316] = 0;
   out_1506154426989793831[317] = 0;
   out_1506154426989793831[318] = 0;
   out_1506154426989793831[319] = 0;
   out_1506154426989793831[320] = 0;
   out_1506154426989793831[321] = 0;
   out_1506154426989793831[322] = 0;
   out_1506154426989793831[323] = 1;
}
void h_4(double *state, double *unused, double *out_617905430348623) {
   out_617905430348623[0] = state[6] + state[9];
   out_617905430348623[1] = state[7] + state[10];
   out_617905430348623[2] = state[8] + state[11];
}
void H_4(double *state, double *unused, double *out_8939050736277292872) {
   out_8939050736277292872[0] = 0;
   out_8939050736277292872[1] = 0;
   out_8939050736277292872[2] = 0;
   out_8939050736277292872[3] = 0;
   out_8939050736277292872[4] = 0;
   out_8939050736277292872[5] = 0;
   out_8939050736277292872[6] = 1;
   out_8939050736277292872[7] = 0;
   out_8939050736277292872[8] = 0;
   out_8939050736277292872[9] = 1;
   out_8939050736277292872[10] = 0;
   out_8939050736277292872[11] = 0;
   out_8939050736277292872[12] = 0;
   out_8939050736277292872[13] = 0;
   out_8939050736277292872[14] = 0;
   out_8939050736277292872[15] = 0;
   out_8939050736277292872[16] = 0;
   out_8939050736277292872[17] = 0;
   out_8939050736277292872[18] = 0;
   out_8939050736277292872[19] = 0;
   out_8939050736277292872[20] = 0;
   out_8939050736277292872[21] = 0;
   out_8939050736277292872[22] = 0;
   out_8939050736277292872[23] = 0;
   out_8939050736277292872[24] = 0;
   out_8939050736277292872[25] = 1;
   out_8939050736277292872[26] = 0;
   out_8939050736277292872[27] = 0;
   out_8939050736277292872[28] = 1;
   out_8939050736277292872[29] = 0;
   out_8939050736277292872[30] = 0;
   out_8939050736277292872[31] = 0;
   out_8939050736277292872[32] = 0;
   out_8939050736277292872[33] = 0;
   out_8939050736277292872[34] = 0;
   out_8939050736277292872[35] = 0;
   out_8939050736277292872[36] = 0;
   out_8939050736277292872[37] = 0;
   out_8939050736277292872[38] = 0;
   out_8939050736277292872[39] = 0;
   out_8939050736277292872[40] = 0;
   out_8939050736277292872[41] = 0;
   out_8939050736277292872[42] = 0;
   out_8939050736277292872[43] = 0;
   out_8939050736277292872[44] = 1;
   out_8939050736277292872[45] = 0;
   out_8939050736277292872[46] = 0;
   out_8939050736277292872[47] = 1;
   out_8939050736277292872[48] = 0;
   out_8939050736277292872[49] = 0;
   out_8939050736277292872[50] = 0;
   out_8939050736277292872[51] = 0;
   out_8939050736277292872[52] = 0;
   out_8939050736277292872[53] = 0;
}
void h_10(double *state, double *unused, double *out_2703635755238932664) {
   out_2703635755238932664[0] = 9.8100000000000005*sin(state[1]) - state[4]*state[8] + state[5]*state[7] + state[12] + state[15];
   out_2703635755238932664[1] = -9.8100000000000005*sin(state[0])*cos(state[1]) + state[3]*state[8] - state[5]*state[6] + state[13] + state[16];
   out_2703635755238932664[2] = -9.8100000000000005*cos(state[0])*cos(state[1]) - state[3]*state[7] + state[4]*state[6] + state[14] + state[17];
}
void H_10(double *state, double *unused, double *out_2621263509537528209) {
   out_2621263509537528209[0] = 0;
   out_2621263509537528209[1] = 9.8100000000000005*cos(state[1]);
   out_2621263509537528209[2] = 0;
   out_2621263509537528209[3] = 0;
   out_2621263509537528209[4] = -state[8];
   out_2621263509537528209[5] = state[7];
   out_2621263509537528209[6] = 0;
   out_2621263509537528209[7] = state[5];
   out_2621263509537528209[8] = -state[4];
   out_2621263509537528209[9] = 0;
   out_2621263509537528209[10] = 0;
   out_2621263509537528209[11] = 0;
   out_2621263509537528209[12] = 1;
   out_2621263509537528209[13] = 0;
   out_2621263509537528209[14] = 0;
   out_2621263509537528209[15] = 1;
   out_2621263509537528209[16] = 0;
   out_2621263509537528209[17] = 0;
   out_2621263509537528209[18] = -9.8100000000000005*cos(state[0])*cos(state[1]);
   out_2621263509537528209[19] = 9.8100000000000005*sin(state[0])*sin(state[1]);
   out_2621263509537528209[20] = 0;
   out_2621263509537528209[21] = state[8];
   out_2621263509537528209[22] = 0;
   out_2621263509537528209[23] = -state[6];
   out_2621263509537528209[24] = -state[5];
   out_2621263509537528209[25] = 0;
   out_2621263509537528209[26] = state[3];
   out_2621263509537528209[27] = 0;
   out_2621263509537528209[28] = 0;
   out_2621263509537528209[29] = 0;
   out_2621263509537528209[30] = 0;
   out_2621263509537528209[31] = 1;
   out_2621263509537528209[32] = 0;
   out_2621263509537528209[33] = 0;
   out_2621263509537528209[34] = 1;
   out_2621263509537528209[35] = 0;
   out_2621263509537528209[36] = 9.8100000000000005*sin(state[0])*cos(state[1]);
   out_2621263509537528209[37] = 9.8100000000000005*sin(state[1])*cos(state[0]);
   out_2621263509537528209[38] = 0;
   out_2621263509537528209[39] = -state[7];
   out_2621263509537528209[40] = state[6];
   out_2621263509537528209[41] = 0;
   out_2621263509537528209[42] = state[4];
   out_2621263509537528209[43] = -state[3];
   out_2621263509537528209[44] = 0;
   out_2621263509537528209[45] = 0;
   out_2621263509537528209[46] = 0;
   out_2621263509537528209[47] = 0;
   out_2621263509537528209[48] = 0;
   out_2621263509537528209[49] = 0;
   out_2621263509537528209[50] = 1;
   out_2621263509537528209[51] = 0;
   out_2621263509537528209[52] = 0;
   out_2621263509537528209[53] = 1;
}
void h_13(double *state, double *unused, double *out_7416996686593676621) {
   out_7416996686593676621[0] = state[3];
   out_7416996686593676621[1] = state[4];
   out_7416996686593676621[2] = state[5];
}
void H_13(double *state, double *unused, double *out_1897062129115557815) {
   out_1897062129115557815[0] = 0;
   out_1897062129115557815[1] = 0;
   out_1897062129115557815[2] = 0;
   out_1897062129115557815[3] = 1;
   out_1897062129115557815[4] = 0;
   out_1897062129115557815[5] = 0;
   out_1897062129115557815[6] = 0;
   out_1897062129115557815[7] = 0;
   out_1897062129115557815[8] = 0;
   out_1897062129115557815[9] = 0;
   out_1897062129115557815[10] = 0;
   out_1897062129115557815[11] = 0;
   out_1897062129115557815[12] = 0;
   out_1897062129115557815[13] = 0;
   out_1897062129115557815[14] = 0;
   out_1897062129115557815[15] = 0;
   out_1897062129115557815[16] = 0;
   out_1897062129115557815[17] = 0;
   out_1897062129115557815[18] = 0;
   out_1897062129115557815[19] = 0;
   out_1897062129115557815[20] = 0;
   out_1897062129115557815[21] = 0;
   out_1897062129115557815[22] = 1;
   out_1897062129115557815[23] = 0;
   out_1897062129115557815[24] = 0;
   out_1897062129115557815[25] = 0;
   out_1897062129115557815[26] = 0;
   out_1897062129115557815[27] = 0;
   out_1897062129115557815[28] = 0;
   out_1897062129115557815[29] = 0;
   out_1897062129115557815[30] = 0;
   out_1897062129115557815[31] = 0;
   out_1897062129115557815[32] = 0;
   out_1897062129115557815[33] = 0;
   out_1897062129115557815[34] = 0;
   out_1897062129115557815[35] = 0;
   out_1897062129115557815[36] = 0;
   out_1897062129115557815[37] = 0;
   out_1897062129115557815[38] = 0;
   out_1897062129115557815[39] = 0;
   out_1897062129115557815[40] = 0;
   out_1897062129115557815[41] = 1;
   out_1897062129115557815[42] = 0;
   out_1897062129115557815[43] = 0;
   out_1897062129115557815[44] = 0;
   out_1897062129115557815[45] = 0;
   out_1897062129115557815[46] = 0;
   out_1897062129115557815[47] = 0;
   out_1897062129115557815[48] = 0;
   out_1897062129115557815[49] = 0;
   out_1897062129115557815[50] = 0;
   out_1897062129115557815[51] = 0;
   out_1897062129115557815[52] = 0;
   out_1897062129115557815[53] = 0;
}
void h_14(double *state, double *unused, double *out_458579580212827819) {
   out_458579580212827819[0] = state[6];
   out_458579580212827819[1] = state[7];
   out_458579580212827819[2] = state[8];
}
void H_14(double *state, double *unused, double *out_5544452481092774215) {
   out_5544452481092774215[0] = 0;
   out_5544452481092774215[1] = 0;
   out_5544452481092774215[2] = 0;
   out_5544452481092774215[3] = 0;
   out_5544452481092774215[4] = 0;
   out_5544452481092774215[5] = 0;
   out_5544452481092774215[6] = 1;
   out_5544452481092774215[7] = 0;
   out_5544452481092774215[8] = 0;
   out_5544452481092774215[9] = 0;
   out_5544452481092774215[10] = 0;
   out_5544452481092774215[11] = 0;
   out_5544452481092774215[12] = 0;
   out_5544452481092774215[13] = 0;
   out_5544452481092774215[14] = 0;
   out_5544452481092774215[15] = 0;
   out_5544452481092774215[16] = 0;
   out_5544452481092774215[17] = 0;
   out_5544452481092774215[18] = 0;
   out_5544452481092774215[19] = 0;
   out_5544452481092774215[20] = 0;
   out_5544452481092774215[21] = 0;
   out_5544452481092774215[22] = 0;
   out_5544452481092774215[23] = 0;
   out_5544452481092774215[24] = 0;
   out_5544452481092774215[25] = 1;
   out_5544452481092774215[26] = 0;
   out_5544452481092774215[27] = 0;
   out_5544452481092774215[28] = 0;
   out_5544452481092774215[29] = 0;
   out_5544452481092774215[30] = 0;
   out_5544452481092774215[31] = 0;
   out_5544452481092774215[32] = 0;
   out_5544452481092774215[33] = 0;
   out_5544452481092774215[34] = 0;
   out_5544452481092774215[35] = 0;
   out_5544452481092774215[36] = 0;
   out_5544452481092774215[37] = 0;
   out_5544452481092774215[38] = 0;
   out_5544452481092774215[39] = 0;
   out_5544452481092774215[40] = 0;
   out_5544452481092774215[41] = 0;
   out_5544452481092774215[42] = 0;
   out_5544452481092774215[43] = 0;
   out_5544452481092774215[44] = 1;
   out_5544452481092774215[45] = 0;
   out_5544452481092774215[46] = 0;
   out_5544452481092774215[47] = 0;
   out_5544452481092774215[48] = 0;
   out_5544452481092774215[49] = 0;
   out_5544452481092774215[50] = 0;
   out_5544452481092774215[51] = 0;
   out_5544452481092774215[52] = 0;
   out_5544452481092774215[53] = 0;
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

void pose_update_4(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea) {
  update<3, 3, 0>(in_x, in_P, h_4, H_4, NULL, in_z, in_R, in_ea, MAHA_THRESH_4);
}
void pose_update_10(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea) {
  update<3, 3, 0>(in_x, in_P, h_10, H_10, NULL, in_z, in_R, in_ea, MAHA_THRESH_10);
}
void pose_update_13(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea) {
  update<3, 3, 0>(in_x, in_P, h_13, H_13, NULL, in_z, in_R, in_ea, MAHA_THRESH_13);
}
void pose_update_14(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea) {
  update<3, 3, 0>(in_x, in_P, h_14, H_14, NULL, in_z, in_R, in_ea, MAHA_THRESH_14);
}
void pose_err_fun(double *nom_x, double *delta_x, double *out_5343651080990610193) {
  err_fun(nom_x, delta_x, out_5343651080990610193);
}
void pose_inv_err_fun(double *nom_x, double *true_x, double *out_8869058828078296686) {
  inv_err_fun(nom_x, true_x, out_8869058828078296686);
}
void pose_H_mod_fun(double *state, double *out_738745852304068105) {
  H_mod_fun(state, out_738745852304068105);
}
void pose_f_fun(double *state, double dt, double *out_374064468631807145) {
  f_fun(state,  dt, out_374064468631807145);
}
void pose_F_fun(double *state, double dt, double *out_1506154426989793831) {
  F_fun(state,  dt, out_1506154426989793831);
}
void pose_h_4(double *state, double *unused, double *out_617905430348623) {
  h_4(state, unused, out_617905430348623);
}
void pose_H_4(double *state, double *unused, double *out_8939050736277292872) {
  H_4(state, unused, out_8939050736277292872);
}
void pose_h_10(double *state, double *unused, double *out_2703635755238932664) {
  h_10(state, unused, out_2703635755238932664);
}
void pose_H_10(double *state, double *unused, double *out_2621263509537528209) {
  H_10(state, unused, out_2621263509537528209);
}
void pose_h_13(double *state, double *unused, double *out_7416996686593676621) {
  h_13(state, unused, out_7416996686593676621);
}
void pose_H_13(double *state, double *unused, double *out_1897062129115557815) {
  H_13(state, unused, out_1897062129115557815);
}
void pose_h_14(double *state, double *unused, double *out_458579580212827819) {
  h_14(state, unused, out_458579580212827819);
}
void pose_H_14(double *state, double *unused, double *out_5544452481092774215) {
  H_14(state, unused, out_5544452481092774215);
}
void pose_predict(double *in_x, double *in_P, double *in_Q, double dt) {
  predict(in_x, in_P, in_Q, dt);
}
}

const EKF pose = {
  .name = "pose",
  .kinds = { 4, 10, 13, 14 },
  .feature_kinds = {  },
  .f_fun = pose_f_fun,
  .F_fun = pose_F_fun,
  .err_fun = pose_err_fun,
  .inv_err_fun = pose_inv_err_fun,
  .H_mod_fun = pose_H_mod_fun,
  .predict = pose_predict,
  .hs = {
    { 4, pose_h_4 },
    { 10, pose_h_10 },
    { 13, pose_h_13 },
    { 14, pose_h_14 },
  },
  .Hs = {
    { 4, pose_H_4 },
    { 10, pose_H_10 },
    { 13, pose_H_13 },
    { 14, pose_H_14 },
  },
  .updates = {
    { 4, pose_update_4 },
    { 10, pose_update_10 },
    { 13, pose_update_13 },
    { 14, pose_update_14 },
  },
  .Hes = {
  },
  .sets = {
  },
  .extra_routines = {
  },
};

ekf_lib_init(pose)

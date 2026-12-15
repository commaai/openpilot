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
void err_fun(double *nom_x, double *delta_x, double *out_1893036443978799118) {
   out_1893036443978799118[0] = delta_x[0] + nom_x[0];
   out_1893036443978799118[1] = delta_x[1] + nom_x[1];
   out_1893036443978799118[2] = delta_x[2] + nom_x[2];
   out_1893036443978799118[3] = delta_x[3] + nom_x[3];
   out_1893036443978799118[4] = delta_x[4] + nom_x[4];
   out_1893036443978799118[5] = delta_x[5] + nom_x[5];
   out_1893036443978799118[6] = delta_x[6] + nom_x[6];
   out_1893036443978799118[7] = delta_x[7] + nom_x[7];
   out_1893036443978799118[8] = delta_x[8] + nom_x[8];
   out_1893036443978799118[9] = delta_x[9] + nom_x[9];
   out_1893036443978799118[10] = delta_x[10] + nom_x[10];
   out_1893036443978799118[11] = delta_x[11] + nom_x[11];
   out_1893036443978799118[12] = delta_x[12] + nom_x[12];
   out_1893036443978799118[13] = delta_x[13] + nom_x[13];
   out_1893036443978799118[14] = delta_x[14] + nom_x[14];
   out_1893036443978799118[15] = delta_x[15] + nom_x[15];
   out_1893036443978799118[16] = delta_x[16] + nom_x[16];
   out_1893036443978799118[17] = delta_x[17] + nom_x[17];
}
void inv_err_fun(double *nom_x, double *true_x, double *out_7701607591979611413) {
   out_7701607591979611413[0] = -nom_x[0] + true_x[0];
   out_7701607591979611413[1] = -nom_x[1] + true_x[1];
   out_7701607591979611413[2] = -nom_x[2] + true_x[2];
   out_7701607591979611413[3] = -nom_x[3] + true_x[3];
   out_7701607591979611413[4] = -nom_x[4] + true_x[4];
   out_7701607591979611413[5] = -nom_x[5] + true_x[5];
   out_7701607591979611413[6] = -nom_x[6] + true_x[6];
   out_7701607591979611413[7] = -nom_x[7] + true_x[7];
   out_7701607591979611413[8] = -nom_x[8] + true_x[8];
   out_7701607591979611413[9] = -nom_x[9] + true_x[9];
   out_7701607591979611413[10] = -nom_x[10] + true_x[10];
   out_7701607591979611413[11] = -nom_x[11] + true_x[11];
   out_7701607591979611413[12] = -nom_x[12] + true_x[12];
   out_7701607591979611413[13] = -nom_x[13] + true_x[13];
   out_7701607591979611413[14] = -nom_x[14] + true_x[14];
   out_7701607591979611413[15] = -nom_x[15] + true_x[15];
   out_7701607591979611413[16] = -nom_x[16] + true_x[16];
   out_7701607591979611413[17] = -nom_x[17] + true_x[17];
}
void H_mod_fun(double *state, double *out_7959519637984641287) {
   out_7959519637984641287[0] = 1.0;
   out_7959519637984641287[1] = 0.0;
   out_7959519637984641287[2] = 0.0;
   out_7959519637984641287[3] = 0.0;
   out_7959519637984641287[4] = 0.0;
   out_7959519637984641287[5] = 0.0;
   out_7959519637984641287[6] = 0.0;
   out_7959519637984641287[7] = 0.0;
   out_7959519637984641287[8] = 0.0;
   out_7959519637984641287[9] = 0.0;
   out_7959519637984641287[10] = 0.0;
   out_7959519637984641287[11] = 0.0;
   out_7959519637984641287[12] = 0.0;
   out_7959519637984641287[13] = 0.0;
   out_7959519637984641287[14] = 0.0;
   out_7959519637984641287[15] = 0.0;
   out_7959519637984641287[16] = 0.0;
   out_7959519637984641287[17] = 0.0;
   out_7959519637984641287[18] = 0.0;
   out_7959519637984641287[19] = 1.0;
   out_7959519637984641287[20] = 0.0;
   out_7959519637984641287[21] = 0.0;
   out_7959519637984641287[22] = 0.0;
   out_7959519637984641287[23] = 0.0;
   out_7959519637984641287[24] = 0.0;
   out_7959519637984641287[25] = 0.0;
   out_7959519637984641287[26] = 0.0;
   out_7959519637984641287[27] = 0.0;
   out_7959519637984641287[28] = 0.0;
   out_7959519637984641287[29] = 0.0;
   out_7959519637984641287[30] = 0.0;
   out_7959519637984641287[31] = 0.0;
   out_7959519637984641287[32] = 0.0;
   out_7959519637984641287[33] = 0.0;
   out_7959519637984641287[34] = 0.0;
   out_7959519637984641287[35] = 0.0;
   out_7959519637984641287[36] = 0.0;
   out_7959519637984641287[37] = 0.0;
   out_7959519637984641287[38] = 1.0;
   out_7959519637984641287[39] = 0.0;
   out_7959519637984641287[40] = 0.0;
   out_7959519637984641287[41] = 0.0;
   out_7959519637984641287[42] = 0.0;
   out_7959519637984641287[43] = 0.0;
   out_7959519637984641287[44] = 0.0;
   out_7959519637984641287[45] = 0.0;
   out_7959519637984641287[46] = 0.0;
   out_7959519637984641287[47] = 0.0;
   out_7959519637984641287[48] = 0.0;
   out_7959519637984641287[49] = 0.0;
   out_7959519637984641287[50] = 0.0;
   out_7959519637984641287[51] = 0.0;
   out_7959519637984641287[52] = 0.0;
   out_7959519637984641287[53] = 0.0;
   out_7959519637984641287[54] = 0.0;
   out_7959519637984641287[55] = 0.0;
   out_7959519637984641287[56] = 0.0;
   out_7959519637984641287[57] = 1.0;
   out_7959519637984641287[58] = 0.0;
   out_7959519637984641287[59] = 0.0;
   out_7959519637984641287[60] = 0.0;
   out_7959519637984641287[61] = 0.0;
   out_7959519637984641287[62] = 0.0;
   out_7959519637984641287[63] = 0.0;
   out_7959519637984641287[64] = 0.0;
   out_7959519637984641287[65] = 0.0;
   out_7959519637984641287[66] = 0.0;
   out_7959519637984641287[67] = 0.0;
   out_7959519637984641287[68] = 0.0;
   out_7959519637984641287[69] = 0.0;
   out_7959519637984641287[70] = 0.0;
   out_7959519637984641287[71] = 0.0;
   out_7959519637984641287[72] = 0.0;
   out_7959519637984641287[73] = 0.0;
   out_7959519637984641287[74] = 0.0;
   out_7959519637984641287[75] = 0.0;
   out_7959519637984641287[76] = 1.0;
   out_7959519637984641287[77] = 0.0;
   out_7959519637984641287[78] = 0.0;
   out_7959519637984641287[79] = 0.0;
   out_7959519637984641287[80] = 0.0;
   out_7959519637984641287[81] = 0.0;
   out_7959519637984641287[82] = 0.0;
   out_7959519637984641287[83] = 0.0;
   out_7959519637984641287[84] = 0.0;
   out_7959519637984641287[85] = 0.0;
   out_7959519637984641287[86] = 0.0;
   out_7959519637984641287[87] = 0.0;
   out_7959519637984641287[88] = 0.0;
   out_7959519637984641287[89] = 0.0;
   out_7959519637984641287[90] = 0.0;
   out_7959519637984641287[91] = 0.0;
   out_7959519637984641287[92] = 0.0;
   out_7959519637984641287[93] = 0.0;
   out_7959519637984641287[94] = 0.0;
   out_7959519637984641287[95] = 1.0;
   out_7959519637984641287[96] = 0.0;
   out_7959519637984641287[97] = 0.0;
   out_7959519637984641287[98] = 0.0;
   out_7959519637984641287[99] = 0.0;
   out_7959519637984641287[100] = 0.0;
   out_7959519637984641287[101] = 0.0;
   out_7959519637984641287[102] = 0.0;
   out_7959519637984641287[103] = 0.0;
   out_7959519637984641287[104] = 0.0;
   out_7959519637984641287[105] = 0.0;
   out_7959519637984641287[106] = 0.0;
   out_7959519637984641287[107] = 0.0;
   out_7959519637984641287[108] = 0.0;
   out_7959519637984641287[109] = 0.0;
   out_7959519637984641287[110] = 0.0;
   out_7959519637984641287[111] = 0.0;
   out_7959519637984641287[112] = 0.0;
   out_7959519637984641287[113] = 0.0;
   out_7959519637984641287[114] = 1.0;
   out_7959519637984641287[115] = 0.0;
   out_7959519637984641287[116] = 0.0;
   out_7959519637984641287[117] = 0.0;
   out_7959519637984641287[118] = 0.0;
   out_7959519637984641287[119] = 0.0;
   out_7959519637984641287[120] = 0.0;
   out_7959519637984641287[121] = 0.0;
   out_7959519637984641287[122] = 0.0;
   out_7959519637984641287[123] = 0.0;
   out_7959519637984641287[124] = 0.0;
   out_7959519637984641287[125] = 0.0;
   out_7959519637984641287[126] = 0.0;
   out_7959519637984641287[127] = 0.0;
   out_7959519637984641287[128] = 0.0;
   out_7959519637984641287[129] = 0.0;
   out_7959519637984641287[130] = 0.0;
   out_7959519637984641287[131] = 0.0;
   out_7959519637984641287[132] = 0.0;
   out_7959519637984641287[133] = 1.0;
   out_7959519637984641287[134] = 0.0;
   out_7959519637984641287[135] = 0.0;
   out_7959519637984641287[136] = 0.0;
   out_7959519637984641287[137] = 0.0;
   out_7959519637984641287[138] = 0.0;
   out_7959519637984641287[139] = 0.0;
   out_7959519637984641287[140] = 0.0;
   out_7959519637984641287[141] = 0.0;
   out_7959519637984641287[142] = 0.0;
   out_7959519637984641287[143] = 0.0;
   out_7959519637984641287[144] = 0.0;
   out_7959519637984641287[145] = 0.0;
   out_7959519637984641287[146] = 0.0;
   out_7959519637984641287[147] = 0.0;
   out_7959519637984641287[148] = 0.0;
   out_7959519637984641287[149] = 0.0;
   out_7959519637984641287[150] = 0.0;
   out_7959519637984641287[151] = 0.0;
   out_7959519637984641287[152] = 1.0;
   out_7959519637984641287[153] = 0.0;
   out_7959519637984641287[154] = 0.0;
   out_7959519637984641287[155] = 0.0;
   out_7959519637984641287[156] = 0.0;
   out_7959519637984641287[157] = 0.0;
   out_7959519637984641287[158] = 0.0;
   out_7959519637984641287[159] = 0.0;
   out_7959519637984641287[160] = 0.0;
   out_7959519637984641287[161] = 0.0;
   out_7959519637984641287[162] = 0.0;
   out_7959519637984641287[163] = 0.0;
   out_7959519637984641287[164] = 0.0;
   out_7959519637984641287[165] = 0.0;
   out_7959519637984641287[166] = 0.0;
   out_7959519637984641287[167] = 0.0;
   out_7959519637984641287[168] = 0.0;
   out_7959519637984641287[169] = 0.0;
   out_7959519637984641287[170] = 0.0;
   out_7959519637984641287[171] = 1.0;
   out_7959519637984641287[172] = 0.0;
   out_7959519637984641287[173] = 0.0;
   out_7959519637984641287[174] = 0.0;
   out_7959519637984641287[175] = 0.0;
   out_7959519637984641287[176] = 0.0;
   out_7959519637984641287[177] = 0.0;
   out_7959519637984641287[178] = 0.0;
   out_7959519637984641287[179] = 0.0;
   out_7959519637984641287[180] = 0.0;
   out_7959519637984641287[181] = 0.0;
   out_7959519637984641287[182] = 0.0;
   out_7959519637984641287[183] = 0.0;
   out_7959519637984641287[184] = 0.0;
   out_7959519637984641287[185] = 0.0;
   out_7959519637984641287[186] = 0.0;
   out_7959519637984641287[187] = 0.0;
   out_7959519637984641287[188] = 0.0;
   out_7959519637984641287[189] = 0.0;
   out_7959519637984641287[190] = 1.0;
   out_7959519637984641287[191] = 0.0;
   out_7959519637984641287[192] = 0.0;
   out_7959519637984641287[193] = 0.0;
   out_7959519637984641287[194] = 0.0;
   out_7959519637984641287[195] = 0.0;
   out_7959519637984641287[196] = 0.0;
   out_7959519637984641287[197] = 0.0;
   out_7959519637984641287[198] = 0.0;
   out_7959519637984641287[199] = 0.0;
   out_7959519637984641287[200] = 0.0;
   out_7959519637984641287[201] = 0.0;
   out_7959519637984641287[202] = 0.0;
   out_7959519637984641287[203] = 0.0;
   out_7959519637984641287[204] = 0.0;
   out_7959519637984641287[205] = 0.0;
   out_7959519637984641287[206] = 0.0;
   out_7959519637984641287[207] = 0.0;
   out_7959519637984641287[208] = 0.0;
   out_7959519637984641287[209] = 1.0;
   out_7959519637984641287[210] = 0.0;
   out_7959519637984641287[211] = 0.0;
   out_7959519637984641287[212] = 0.0;
   out_7959519637984641287[213] = 0.0;
   out_7959519637984641287[214] = 0.0;
   out_7959519637984641287[215] = 0.0;
   out_7959519637984641287[216] = 0.0;
   out_7959519637984641287[217] = 0.0;
   out_7959519637984641287[218] = 0.0;
   out_7959519637984641287[219] = 0.0;
   out_7959519637984641287[220] = 0.0;
   out_7959519637984641287[221] = 0.0;
   out_7959519637984641287[222] = 0.0;
   out_7959519637984641287[223] = 0.0;
   out_7959519637984641287[224] = 0.0;
   out_7959519637984641287[225] = 0.0;
   out_7959519637984641287[226] = 0.0;
   out_7959519637984641287[227] = 0.0;
   out_7959519637984641287[228] = 1.0;
   out_7959519637984641287[229] = 0.0;
   out_7959519637984641287[230] = 0.0;
   out_7959519637984641287[231] = 0.0;
   out_7959519637984641287[232] = 0.0;
   out_7959519637984641287[233] = 0.0;
   out_7959519637984641287[234] = 0.0;
   out_7959519637984641287[235] = 0.0;
   out_7959519637984641287[236] = 0.0;
   out_7959519637984641287[237] = 0.0;
   out_7959519637984641287[238] = 0.0;
   out_7959519637984641287[239] = 0.0;
   out_7959519637984641287[240] = 0.0;
   out_7959519637984641287[241] = 0.0;
   out_7959519637984641287[242] = 0.0;
   out_7959519637984641287[243] = 0.0;
   out_7959519637984641287[244] = 0.0;
   out_7959519637984641287[245] = 0.0;
   out_7959519637984641287[246] = 0.0;
   out_7959519637984641287[247] = 1.0;
   out_7959519637984641287[248] = 0.0;
   out_7959519637984641287[249] = 0.0;
   out_7959519637984641287[250] = 0.0;
   out_7959519637984641287[251] = 0.0;
   out_7959519637984641287[252] = 0.0;
   out_7959519637984641287[253] = 0.0;
   out_7959519637984641287[254] = 0.0;
   out_7959519637984641287[255] = 0.0;
   out_7959519637984641287[256] = 0.0;
   out_7959519637984641287[257] = 0.0;
   out_7959519637984641287[258] = 0.0;
   out_7959519637984641287[259] = 0.0;
   out_7959519637984641287[260] = 0.0;
   out_7959519637984641287[261] = 0.0;
   out_7959519637984641287[262] = 0.0;
   out_7959519637984641287[263] = 0.0;
   out_7959519637984641287[264] = 0.0;
   out_7959519637984641287[265] = 0.0;
   out_7959519637984641287[266] = 1.0;
   out_7959519637984641287[267] = 0.0;
   out_7959519637984641287[268] = 0.0;
   out_7959519637984641287[269] = 0.0;
   out_7959519637984641287[270] = 0.0;
   out_7959519637984641287[271] = 0.0;
   out_7959519637984641287[272] = 0.0;
   out_7959519637984641287[273] = 0.0;
   out_7959519637984641287[274] = 0.0;
   out_7959519637984641287[275] = 0.0;
   out_7959519637984641287[276] = 0.0;
   out_7959519637984641287[277] = 0.0;
   out_7959519637984641287[278] = 0.0;
   out_7959519637984641287[279] = 0.0;
   out_7959519637984641287[280] = 0.0;
   out_7959519637984641287[281] = 0.0;
   out_7959519637984641287[282] = 0.0;
   out_7959519637984641287[283] = 0.0;
   out_7959519637984641287[284] = 0.0;
   out_7959519637984641287[285] = 1.0;
   out_7959519637984641287[286] = 0.0;
   out_7959519637984641287[287] = 0.0;
   out_7959519637984641287[288] = 0.0;
   out_7959519637984641287[289] = 0.0;
   out_7959519637984641287[290] = 0.0;
   out_7959519637984641287[291] = 0.0;
   out_7959519637984641287[292] = 0.0;
   out_7959519637984641287[293] = 0.0;
   out_7959519637984641287[294] = 0.0;
   out_7959519637984641287[295] = 0.0;
   out_7959519637984641287[296] = 0.0;
   out_7959519637984641287[297] = 0.0;
   out_7959519637984641287[298] = 0.0;
   out_7959519637984641287[299] = 0.0;
   out_7959519637984641287[300] = 0.0;
   out_7959519637984641287[301] = 0.0;
   out_7959519637984641287[302] = 0.0;
   out_7959519637984641287[303] = 0.0;
   out_7959519637984641287[304] = 1.0;
   out_7959519637984641287[305] = 0.0;
   out_7959519637984641287[306] = 0.0;
   out_7959519637984641287[307] = 0.0;
   out_7959519637984641287[308] = 0.0;
   out_7959519637984641287[309] = 0.0;
   out_7959519637984641287[310] = 0.0;
   out_7959519637984641287[311] = 0.0;
   out_7959519637984641287[312] = 0.0;
   out_7959519637984641287[313] = 0.0;
   out_7959519637984641287[314] = 0.0;
   out_7959519637984641287[315] = 0.0;
   out_7959519637984641287[316] = 0.0;
   out_7959519637984641287[317] = 0.0;
   out_7959519637984641287[318] = 0.0;
   out_7959519637984641287[319] = 0.0;
   out_7959519637984641287[320] = 0.0;
   out_7959519637984641287[321] = 0.0;
   out_7959519637984641287[322] = 0.0;
   out_7959519637984641287[323] = 1.0;
}
void f_fun(double *state, double dt, double *out_2936840769919160614) {
   out_2936840769919160614[0] = atan2((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), -(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]));
   out_2936840769919160614[1] = asin(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]));
   out_2936840769919160614[2] = atan2(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), -(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]));
   out_2936840769919160614[3] = dt*state[12] + state[3];
   out_2936840769919160614[4] = dt*state[13] + state[4];
   out_2936840769919160614[5] = dt*state[14] + state[5];
   out_2936840769919160614[6] = state[6];
   out_2936840769919160614[7] = state[7];
   out_2936840769919160614[8] = state[8];
   out_2936840769919160614[9] = state[9];
   out_2936840769919160614[10] = state[10];
   out_2936840769919160614[11] = state[11];
   out_2936840769919160614[12] = state[12];
   out_2936840769919160614[13] = state[13];
   out_2936840769919160614[14] = state[14];
   out_2936840769919160614[15] = state[15];
   out_2936840769919160614[16] = state[16];
   out_2936840769919160614[17] = state[17];
}
void F_fun(double *state, double dt, double *out_8769824835865985625) {
   out_8769824835865985625[0] = ((-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*cos(state[0])*cos(state[1]) - sin(state[0])*cos(dt*state[6])*cos(dt*state[7])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + ((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*cos(state[0])*cos(state[1]) - sin(dt*state[6])*sin(state[0])*cos(dt*state[7])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_8769824835865985625[1] = ((-sin(dt*state[6])*sin(dt*state[8]) - sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*cos(state[1]) - (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*sin(state[1]) - sin(state[1])*cos(dt*state[6])*cos(dt*state[7])*cos(state[0]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*sin(state[1]) + (-sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) + sin(dt*state[8])*cos(dt*state[6]))*cos(state[1]) - sin(dt*state[6])*sin(state[1])*cos(dt*state[7])*cos(state[0]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_8769824835865985625[2] = 0;
   out_8769824835865985625[3] = 0;
   out_8769824835865985625[4] = 0;
   out_8769824835865985625[5] = 0;
   out_8769824835865985625[6] = (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(dt*cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*sin(dt*state[8]) - dt*sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-dt*sin(dt*state[6])*cos(dt*state[8]) + dt*sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) - dt*cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (dt*sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_8769824835865985625[7] = (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[6])*sin(dt*state[7])*cos(state[0])*cos(state[1]) + dt*sin(dt*state[6])*sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) - dt*sin(dt*state[6])*sin(state[1])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[7])*cos(dt*state[6])*cos(state[0])*cos(state[1]) + dt*sin(dt*state[8])*sin(state[0])*cos(dt*state[6])*cos(dt*state[7])*cos(state[1]) - dt*sin(state[1])*cos(dt*state[6])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_8769824835865985625[8] = ((dt*sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + dt*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (dt*sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + ((dt*sin(dt*state[6])*sin(dt*state[8]) + dt*sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*cos(dt*state[8]) + dt*sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_8769824835865985625[9] = 0;
   out_8769824835865985625[10] = 0;
   out_8769824835865985625[11] = 0;
   out_8769824835865985625[12] = 0;
   out_8769824835865985625[13] = 0;
   out_8769824835865985625[14] = 0;
   out_8769824835865985625[15] = 0;
   out_8769824835865985625[16] = 0;
   out_8769824835865985625[17] = 0;
   out_8769824835865985625[18] = (-sin(dt*state[7])*sin(state[0])*cos(state[1]) - sin(dt*state[8])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_8769824835865985625[19] = (-sin(dt*state[7])*sin(state[1])*cos(state[0]) + sin(dt*state[8])*sin(state[0])*sin(state[1])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_8769824835865985625[20] = 0;
   out_8769824835865985625[21] = 0;
   out_8769824835865985625[22] = 0;
   out_8769824835865985625[23] = 0;
   out_8769824835865985625[24] = 0;
   out_8769824835865985625[25] = (dt*sin(dt*state[7])*sin(dt*state[8])*sin(state[0])*cos(state[1]) - dt*sin(dt*state[7])*sin(state[1])*cos(dt*state[8]) + dt*cos(dt*state[7])*cos(state[0])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_8769824835865985625[26] = (-dt*sin(dt*state[8])*sin(state[1])*cos(dt*state[7]) - dt*sin(state[0])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_8769824835865985625[27] = 0;
   out_8769824835865985625[28] = 0;
   out_8769824835865985625[29] = 0;
   out_8769824835865985625[30] = 0;
   out_8769824835865985625[31] = 0;
   out_8769824835865985625[32] = 0;
   out_8769824835865985625[33] = 0;
   out_8769824835865985625[34] = 0;
   out_8769824835865985625[35] = 0;
   out_8769824835865985625[36] = ((sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[7]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[7]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_8769824835865985625[37] = (-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(-sin(dt*state[7])*sin(state[2])*cos(state[0])*cos(state[1]) + sin(dt*state[8])*sin(state[0])*sin(state[2])*cos(dt*state[7])*cos(state[1]) - sin(state[1])*sin(state[2])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*(-sin(dt*state[7])*cos(state[0])*cos(state[1])*cos(state[2]) + sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1])*cos(state[2]) - sin(state[1])*cos(dt*state[7])*cos(dt*state[8])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_8769824835865985625[38] = ((-sin(state[0])*sin(state[2]) - sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (-sin(state[0])*sin(state[1])*sin(state[2]) - cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_8769824835865985625[39] = 0;
   out_8769824835865985625[40] = 0;
   out_8769824835865985625[41] = 0;
   out_8769824835865985625[42] = 0;
   out_8769824835865985625[43] = (-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(dt*(sin(state[0])*cos(state[2]) - sin(state[1])*sin(state[2])*cos(state[0]))*cos(dt*state[7]) - dt*(sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[7])*sin(dt*state[8]) - dt*sin(dt*state[7])*sin(state[2])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*(dt*(-sin(state[0])*sin(state[2]) - sin(state[1])*cos(state[0])*cos(state[2]))*cos(dt*state[7]) - dt*(sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[7])*sin(dt*state[8]) - dt*sin(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_8769824835865985625[44] = (dt*(sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*cos(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*sin(state[2])*cos(dt*state[7])*cos(state[1]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + (dt*(sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*cos(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[7])*cos(state[1])*cos(state[2]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_8769824835865985625[45] = 0;
   out_8769824835865985625[46] = 0;
   out_8769824835865985625[47] = 0;
   out_8769824835865985625[48] = 0;
   out_8769824835865985625[49] = 0;
   out_8769824835865985625[50] = 0;
   out_8769824835865985625[51] = 0;
   out_8769824835865985625[52] = 0;
   out_8769824835865985625[53] = 0;
   out_8769824835865985625[54] = 0;
   out_8769824835865985625[55] = 0;
   out_8769824835865985625[56] = 0;
   out_8769824835865985625[57] = 1;
   out_8769824835865985625[58] = 0;
   out_8769824835865985625[59] = 0;
   out_8769824835865985625[60] = 0;
   out_8769824835865985625[61] = 0;
   out_8769824835865985625[62] = 0;
   out_8769824835865985625[63] = 0;
   out_8769824835865985625[64] = 0;
   out_8769824835865985625[65] = 0;
   out_8769824835865985625[66] = dt;
   out_8769824835865985625[67] = 0;
   out_8769824835865985625[68] = 0;
   out_8769824835865985625[69] = 0;
   out_8769824835865985625[70] = 0;
   out_8769824835865985625[71] = 0;
   out_8769824835865985625[72] = 0;
   out_8769824835865985625[73] = 0;
   out_8769824835865985625[74] = 0;
   out_8769824835865985625[75] = 0;
   out_8769824835865985625[76] = 1;
   out_8769824835865985625[77] = 0;
   out_8769824835865985625[78] = 0;
   out_8769824835865985625[79] = 0;
   out_8769824835865985625[80] = 0;
   out_8769824835865985625[81] = 0;
   out_8769824835865985625[82] = 0;
   out_8769824835865985625[83] = 0;
   out_8769824835865985625[84] = 0;
   out_8769824835865985625[85] = dt;
   out_8769824835865985625[86] = 0;
   out_8769824835865985625[87] = 0;
   out_8769824835865985625[88] = 0;
   out_8769824835865985625[89] = 0;
   out_8769824835865985625[90] = 0;
   out_8769824835865985625[91] = 0;
   out_8769824835865985625[92] = 0;
   out_8769824835865985625[93] = 0;
   out_8769824835865985625[94] = 0;
   out_8769824835865985625[95] = 1;
   out_8769824835865985625[96] = 0;
   out_8769824835865985625[97] = 0;
   out_8769824835865985625[98] = 0;
   out_8769824835865985625[99] = 0;
   out_8769824835865985625[100] = 0;
   out_8769824835865985625[101] = 0;
   out_8769824835865985625[102] = 0;
   out_8769824835865985625[103] = 0;
   out_8769824835865985625[104] = dt;
   out_8769824835865985625[105] = 0;
   out_8769824835865985625[106] = 0;
   out_8769824835865985625[107] = 0;
   out_8769824835865985625[108] = 0;
   out_8769824835865985625[109] = 0;
   out_8769824835865985625[110] = 0;
   out_8769824835865985625[111] = 0;
   out_8769824835865985625[112] = 0;
   out_8769824835865985625[113] = 0;
   out_8769824835865985625[114] = 1;
   out_8769824835865985625[115] = 0;
   out_8769824835865985625[116] = 0;
   out_8769824835865985625[117] = 0;
   out_8769824835865985625[118] = 0;
   out_8769824835865985625[119] = 0;
   out_8769824835865985625[120] = 0;
   out_8769824835865985625[121] = 0;
   out_8769824835865985625[122] = 0;
   out_8769824835865985625[123] = 0;
   out_8769824835865985625[124] = 0;
   out_8769824835865985625[125] = 0;
   out_8769824835865985625[126] = 0;
   out_8769824835865985625[127] = 0;
   out_8769824835865985625[128] = 0;
   out_8769824835865985625[129] = 0;
   out_8769824835865985625[130] = 0;
   out_8769824835865985625[131] = 0;
   out_8769824835865985625[132] = 0;
   out_8769824835865985625[133] = 1;
   out_8769824835865985625[134] = 0;
   out_8769824835865985625[135] = 0;
   out_8769824835865985625[136] = 0;
   out_8769824835865985625[137] = 0;
   out_8769824835865985625[138] = 0;
   out_8769824835865985625[139] = 0;
   out_8769824835865985625[140] = 0;
   out_8769824835865985625[141] = 0;
   out_8769824835865985625[142] = 0;
   out_8769824835865985625[143] = 0;
   out_8769824835865985625[144] = 0;
   out_8769824835865985625[145] = 0;
   out_8769824835865985625[146] = 0;
   out_8769824835865985625[147] = 0;
   out_8769824835865985625[148] = 0;
   out_8769824835865985625[149] = 0;
   out_8769824835865985625[150] = 0;
   out_8769824835865985625[151] = 0;
   out_8769824835865985625[152] = 1;
   out_8769824835865985625[153] = 0;
   out_8769824835865985625[154] = 0;
   out_8769824835865985625[155] = 0;
   out_8769824835865985625[156] = 0;
   out_8769824835865985625[157] = 0;
   out_8769824835865985625[158] = 0;
   out_8769824835865985625[159] = 0;
   out_8769824835865985625[160] = 0;
   out_8769824835865985625[161] = 0;
   out_8769824835865985625[162] = 0;
   out_8769824835865985625[163] = 0;
   out_8769824835865985625[164] = 0;
   out_8769824835865985625[165] = 0;
   out_8769824835865985625[166] = 0;
   out_8769824835865985625[167] = 0;
   out_8769824835865985625[168] = 0;
   out_8769824835865985625[169] = 0;
   out_8769824835865985625[170] = 0;
   out_8769824835865985625[171] = 1;
   out_8769824835865985625[172] = 0;
   out_8769824835865985625[173] = 0;
   out_8769824835865985625[174] = 0;
   out_8769824835865985625[175] = 0;
   out_8769824835865985625[176] = 0;
   out_8769824835865985625[177] = 0;
   out_8769824835865985625[178] = 0;
   out_8769824835865985625[179] = 0;
   out_8769824835865985625[180] = 0;
   out_8769824835865985625[181] = 0;
   out_8769824835865985625[182] = 0;
   out_8769824835865985625[183] = 0;
   out_8769824835865985625[184] = 0;
   out_8769824835865985625[185] = 0;
   out_8769824835865985625[186] = 0;
   out_8769824835865985625[187] = 0;
   out_8769824835865985625[188] = 0;
   out_8769824835865985625[189] = 0;
   out_8769824835865985625[190] = 1;
   out_8769824835865985625[191] = 0;
   out_8769824835865985625[192] = 0;
   out_8769824835865985625[193] = 0;
   out_8769824835865985625[194] = 0;
   out_8769824835865985625[195] = 0;
   out_8769824835865985625[196] = 0;
   out_8769824835865985625[197] = 0;
   out_8769824835865985625[198] = 0;
   out_8769824835865985625[199] = 0;
   out_8769824835865985625[200] = 0;
   out_8769824835865985625[201] = 0;
   out_8769824835865985625[202] = 0;
   out_8769824835865985625[203] = 0;
   out_8769824835865985625[204] = 0;
   out_8769824835865985625[205] = 0;
   out_8769824835865985625[206] = 0;
   out_8769824835865985625[207] = 0;
   out_8769824835865985625[208] = 0;
   out_8769824835865985625[209] = 1;
   out_8769824835865985625[210] = 0;
   out_8769824835865985625[211] = 0;
   out_8769824835865985625[212] = 0;
   out_8769824835865985625[213] = 0;
   out_8769824835865985625[214] = 0;
   out_8769824835865985625[215] = 0;
   out_8769824835865985625[216] = 0;
   out_8769824835865985625[217] = 0;
   out_8769824835865985625[218] = 0;
   out_8769824835865985625[219] = 0;
   out_8769824835865985625[220] = 0;
   out_8769824835865985625[221] = 0;
   out_8769824835865985625[222] = 0;
   out_8769824835865985625[223] = 0;
   out_8769824835865985625[224] = 0;
   out_8769824835865985625[225] = 0;
   out_8769824835865985625[226] = 0;
   out_8769824835865985625[227] = 0;
   out_8769824835865985625[228] = 1;
   out_8769824835865985625[229] = 0;
   out_8769824835865985625[230] = 0;
   out_8769824835865985625[231] = 0;
   out_8769824835865985625[232] = 0;
   out_8769824835865985625[233] = 0;
   out_8769824835865985625[234] = 0;
   out_8769824835865985625[235] = 0;
   out_8769824835865985625[236] = 0;
   out_8769824835865985625[237] = 0;
   out_8769824835865985625[238] = 0;
   out_8769824835865985625[239] = 0;
   out_8769824835865985625[240] = 0;
   out_8769824835865985625[241] = 0;
   out_8769824835865985625[242] = 0;
   out_8769824835865985625[243] = 0;
   out_8769824835865985625[244] = 0;
   out_8769824835865985625[245] = 0;
   out_8769824835865985625[246] = 0;
   out_8769824835865985625[247] = 1;
   out_8769824835865985625[248] = 0;
   out_8769824835865985625[249] = 0;
   out_8769824835865985625[250] = 0;
   out_8769824835865985625[251] = 0;
   out_8769824835865985625[252] = 0;
   out_8769824835865985625[253] = 0;
   out_8769824835865985625[254] = 0;
   out_8769824835865985625[255] = 0;
   out_8769824835865985625[256] = 0;
   out_8769824835865985625[257] = 0;
   out_8769824835865985625[258] = 0;
   out_8769824835865985625[259] = 0;
   out_8769824835865985625[260] = 0;
   out_8769824835865985625[261] = 0;
   out_8769824835865985625[262] = 0;
   out_8769824835865985625[263] = 0;
   out_8769824835865985625[264] = 0;
   out_8769824835865985625[265] = 0;
   out_8769824835865985625[266] = 1;
   out_8769824835865985625[267] = 0;
   out_8769824835865985625[268] = 0;
   out_8769824835865985625[269] = 0;
   out_8769824835865985625[270] = 0;
   out_8769824835865985625[271] = 0;
   out_8769824835865985625[272] = 0;
   out_8769824835865985625[273] = 0;
   out_8769824835865985625[274] = 0;
   out_8769824835865985625[275] = 0;
   out_8769824835865985625[276] = 0;
   out_8769824835865985625[277] = 0;
   out_8769824835865985625[278] = 0;
   out_8769824835865985625[279] = 0;
   out_8769824835865985625[280] = 0;
   out_8769824835865985625[281] = 0;
   out_8769824835865985625[282] = 0;
   out_8769824835865985625[283] = 0;
   out_8769824835865985625[284] = 0;
   out_8769824835865985625[285] = 1;
   out_8769824835865985625[286] = 0;
   out_8769824835865985625[287] = 0;
   out_8769824835865985625[288] = 0;
   out_8769824835865985625[289] = 0;
   out_8769824835865985625[290] = 0;
   out_8769824835865985625[291] = 0;
   out_8769824835865985625[292] = 0;
   out_8769824835865985625[293] = 0;
   out_8769824835865985625[294] = 0;
   out_8769824835865985625[295] = 0;
   out_8769824835865985625[296] = 0;
   out_8769824835865985625[297] = 0;
   out_8769824835865985625[298] = 0;
   out_8769824835865985625[299] = 0;
   out_8769824835865985625[300] = 0;
   out_8769824835865985625[301] = 0;
   out_8769824835865985625[302] = 0;
   out_8769824835865985625[303] = 0;
   out_8769824835865985625[304] = 1;
   out_8769824835865985625[305] = 0;
   out_8769824835865985625[306] = 0;
   out_8769824835865985625[307] = 0;
   out_8769824835865985625[308] = 0;
   out_8769824835865985625[309] = 0;
   out_8769824835865985625[310] = 0;
   out_8769824835865985625[311] = 0;
   out_8769824835865985625[312] = 0;
   out_8769824835865985625[313] = 0;
   out_8769824835865985625[314] = 0;
   out_8769824835865985625[315] = 0;
   out_8769824835865985625[316] = 0;
   out_8769824835865985625[317] = 0;
   out_8769824835865985625[318] = 0;
   out_8769824835865985625[319] = 0;
   out_8769824835865985625[320] = 0;
   out_8769824835865985625[321] = 0;
   out_8769824835865985625[322] = 0;
   out_8769824835865985625[323] = 1;
}
void h_4(double *state, double *unused, double *out_2890287364231407347) {
   out_2890287364231407347[0] = state[6] + state[9];
   out_2890287364231407347[1] = state[7] + state[10];
   out_2890287364231407347[2] = state[8] + state[11];
}
void H_4(double *state, double *unused, double *out_7213002356933961076) {
   out_7213002356933961076[0] = 0;
   out_7213002356933961076[1] = 0;
   out_7213002356933961076[2] = 0;
   out_7213002356933961076[3] = 0;
   out_7213002356933961076[4] = 0;
   out_7213002356933961076[5] = 0;
   out_7213002356933961076[6] = 1;
   out_7213002356933961076[7] = 0;
   out_7213002356933961076[8] = 0;
   out_7213002356933961076[9] = 1;
   out_7213002356933961076[10] = 0;
   out_7213002356933961076[11] = 0;
   out_7213002356933961076[12] = 0;
   out_7213002356933961076[13] = 0;
   out_7213002356933961076[14] = 0;
   out_7213002356933961076[15] = 0;
   out_7213002356933961076[16] = 0;
   out_7213002356933961076[17] = 0;
   out_7213002356933961076[18] = 0;
   out_7213002356933961076[19] = 0;
   out_7213002356933961076[20] = 0;
   out_7213002356933961076[21] = 0;
   out_7213002356933961076[22] = 0;
   out_7213002356933961076[23] = 0;
   out_7213002356933961076[24] = 0;
   out_7213002356933961076[25] = 1;
   out_7213002356933961076[26] = 0;
   out_7213002356933961076[27] = 0;
   out_7213002356933961076[28] = 1;
   out_7213002356933961076[29] = 0;
   out_7213002356933961076[30] = 0;
   out_7213002356933961076[31] = 0;
   out_7213002356933961076[32] = 0;
   out_7213002356933961076[33] = 0;
   out_7213002356933961076[34] = 0;
   out_7213002356933961076[35] = 0;
   out_7213002356933961076[36] = 0;
   out_7213002356933961076[37] = 0;
   out_7213002356933961076[38] = 0;
   out_7213002356933961076[39] = 0;
   out_7213002356933961076[40] = 0;
   out_7213002356933961076[41] = 0;
   out_7213002356933961076[42] = 0;
   out_7213002356933961076[43] = 0;
   out_7213002356933961076[44] = 1;
   out_7213002356933961076[45] = 0;
   out_7213002356933961076[46] = 0;
   out_7213002356933961076[47] = 1;
   out_7213002356933961076[48] = 0;
   out_7213002356933961076[49] = 0;
   out_7213002356933961076[50] = 0;
   out_7213002356933961076[51] = 0;
   out_7213002356933961076[52] = 0;
   out_7213002356933961076[53] = 0;
}
void h_10(double *state, double *unused, double *out_3769974600857698733) {
   out_3769974600857698733[0] = 9.8100000000000005*sin(state[1]) - state[4]*state[8] + state[5]*state[7] + state[12] + state[15];
   out_3769974600857698733[1] = -9.8100000000000005*sin(state[0])*cos(state[1]) + state[3]*state[8] - state[5]*state[6] + state[13] + state[16];
   out_3769974600857698733[2] = -9.8100000000000005*cos(state[0])*cos(state[1]) - state[3]*state[7] + state[4]*state[6] + state[14] + state[17];
}
void H_10(double *state, double *unused, double *out_6605192533179427769) {
   out_6605192533179427769[0] = 0;
   out_6605192533179427769[1] = 9.8100000000000005*cos(state[1]);
   out_6605192533179427769[2] = 0;
   out_6605192533179427769[3] = 0;
   out_6605192533179427769[4] = -state[8];
   out_6605192533179427769[5] = state[7];
   out_6605192533179427769[6] = 0;
   out_6605192533179427769[7] = state[5];
   out_6605192533179427769[8] = -state[4];
   out_6605192533179427769[9] = 0;
   out_6605192533179427769[10] = 0;
   out_6605192533179427769[11] = 0;
   out_6605192533179427769[12] = 1;
   out_6605192533179427769[13] = 0;
   out_6605192533179427769[14] = 0;
   out_6605192533179427769[15] = 1;
   out_6605192533179427769[16] = 0;
   out_6605192533179427769[17] = 0;
   out_6605192533179427769[18] = -9.8100000000000005*cos(state[0])*cos(state[1]);
   out_6605192533179427769[19] = 9.8100000000000005*sin(state[0])*sin(state[1]);
   out_6605192533179427769[20] = 0;
   out_6605192533179427769[21] = state[8];
   out_6605192533179427769[22] = 0;
   out_6605192533179427769[23] = -state[6];
   out_6605192533179427769[24] = -state[5];
   out_6605192533179427769[25] = 0;
   out_6605192533179427769[26] = state[3];
   out_6605192533179427769[27] = 0;
   out_6605192533179427769[28] = 0;
   out_6605192533179427769[29] = 0;
   out_6605192533179427769[30] = 0;
   out_6605192533179427769[31] = 1;
   out_6605192533179427769[32] = 0;
   out_6605192533179427769[33] = 0;
   out_6605192533179427769[34] = 1;
   out_6605192533179427769[35] = 0;
   out_6605192533179427769[36] = 9.8100000000000005*sin(state[0])*cos(state[1]);
   out_6605192533179427769[37] = 9.8100000000000005*sin(state[1])*cos(state[0]);
   out_6605192533179427769[38] = 0;
   out_6605192533179427769[39] = -state[7];
   out_6605192533179427769[40] = state[6];
   out_6605192533179427769[41] = 0;
   out_6605192533179427769[42] = state[4];
   out_6605192533179427769[43] = -state[3];
   out_6605192533179427769[44] = 0;
   out_6605192533179427769[45] = 0;
   out_6605192533179427769[46] = 0;
   out_6605192533179427769[47] = 0;
   out_6605192533179427769[48] = 0;
   out_6605192533179427769[49] = 0;
   out_6605192533179427769[50] = 1;
   out_6605192533179427769[51] = 0;
   out_6605192533179427769[52] = 0;
   out_6605192533179427769[53] = 1;
}
void h_13(double *state, double *unused, double *out_3260218233696027772) {
   out_3260218233696027772[0] = state[3];
   out_3260218233696027772[1] = state[4];
   out_3260218233696027772[2] = state[5];
}
void H_13(double *state, double *unused, double *out_8021467891443257739) {
   out_8021467891443257739[0] = 0;
   out_8021467891443257739[1] = 0;
   out_8021467891443257739[2] = 0;
   out_8021467891443257739[3] = 1;
   out_8021467891443257739[4] = 0;
   out_8021467891443257739[5] = 0;
   out_8021467891443257739[6] = 0;
   out_8021467891443257739[7] = 0;
   out_8021467891443257739[8] = 0;
   out_8021467891443257739[9] = 0;
   out_8021467891443257739[10] = 0;
   out_8021467891443257739[11] = 0;
   out_8021467891443257739[12] = 0;
   out_8021467891443257739[13] = 0;
   out_8021467891443257739[14] = 0;
   out_8021467891443257739[15] = 0;
   out_8021467891443257739[16] = 0;
   out_8021467891443257739[17] = 0;
   out_8021467891443257739[18] = 0;
   out_8021467891443257739[19] = 0;
   out_8021467891443257739[20] = 0;
   out_8021467891443257739[21] = 0;
   out_8021467891443257739[22] = 1;
   out_8021467891443257739[23] = 0;
   out_8021467891443257739[24] = 0;
   out_8021467891443257739[25] = 0;
   out_8021467891443257739[26] = 0;
   out_8021467891443257739[27] = 0;
   out_8021467891443257739[28] = 0;
   out_8021467891443257739[29] = 0;
   out_8021467891443257739[30] = 0;
   out_8021467891443257739[31] = 0;
   out_8021467891443257739[32] = 0;
   out_8021467891443257739[33] = 0;
   out_8021467891443257739[34] = 0;
   out_8021467891443257739[35] = 0;
   out_8021467891443257739[36] = 0;
   out_8021467891443257739[37] = 0;
   out_8021467891443257739[38] = 0;
   out_8021467891443257739[39] = 0;
   out_8021467891443257739[40] = 0;
   out_8021467891443257739[41] = 1;
   out_8021467891443257739[42] = 0;
   out_8021467891443257739[43] = 0;
   out_8021467891443257739[44] = 0;
   out_8021467891443257739[45] = 0;
   out_8021467891443257739[46] = 0;
   out_8021467891443257739[47] = 0;
   out_8021467891443257739[48] = 0;
   out_8021467891443257739[49] = 0;
   out_8021467891443257739[50] = 0;
   out_8021467891443257739[51] = 0;
   out_8021467891443257739[52] = 0;
   out_8021467891443257739[53] = 0;
}
void h_14(double *state, double *unused, double *out_8209566563057297468) {
   out_8209566563057297468[0] = state[6];
   out_8209566563057297468[1] = state[7];
   out_8209566563057297468[2] = state[8];
}
void H_14(double *state, double *unused, double *out_7270500860436106011) {
   out_7270500860436106011[0] = 0;
   out_7270500860436106011[1] = 0;
   out_7270500860436106011[2] = 0;
   out_7270500860436106011[3] = 0;
   out_7270500860436106011[4] = 0;
   out_7270500860436106011[5] = 0;
   out_7270500860436106011[6] = 1;
   out_7270500860436106011[7] = 0;
   out_7270500860436106011[8] = 0;
   out_7270500860436106011[9] = 0;
   out_7270500860436106011[10] = 0;
   out_7270500860436106011[11] = 0;
   out_7270500860436106011[12] = 0;
   out_7270500860436106011[13] = 0;
   out_7270500860436106011[14] = 0;
   out_7270500860436106011[15] = 0;
   out_7270500860436106011[16] = 0;
   out_7270500860436106011[17] = 0;
   out_7270500860436106011[18] = 0;
   out_7270500860436106011[19] = 0;
   out_7270500860436106011[20] = 0;
   out_7270500860436106011[21] = 0;
   out_7270500860436106011[22] = 0;
   out_7270500860436106011[23] = 0;
   out_7270500860436106011[24] = 0;
   out_7270500860436106011[25] = 1;
   out_7270500860436106011[26] = 0;
   out_7270500860436106011[27] = 0;
   out_7270500860436106011[28] = 0;
   out_7270500860436106011[29] = 0;
   out_7270500860436106011[30] = 0;
   out_7270500860436106011[31] = 0;
   out_7270500860436106011[32] = 0;
   out_7270500860436106011[33] = 0;
   out_7270500860436106011[34] = 0;
   out_7270500860436106011[35] = 0;
   out_7270500860436106011[36] = 0;
   out_7270500860436106011[37] = 0;
   out_7270500860436106011[38] = 0;
   out_7270500860436106011[39] = 0;
   out_7270500860436106011[40] = 0;
   out_7270500860436106011[41] = 0;
   out_7270500860436106011[42] = 0;
   out_7270500860436106011[43] = 0;
   out_7270500860436106011[44] = 1;
   out_7270500860436106011[45] = 0;
   out_7270500860436106011[46] = 0;
   out_7270500860436106011[47] = 0;
   out_7270500860436106011[48] = 0;
   out_7270500860436106011[49] = 0;
   out_7270500860436106011[50] = 0;
   out_7270500860436106011[51] = 0;
   out_7270500860436106011[52] = 0;
   out_7270500860436106011[53] = 0;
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
void pose_err_fun(double *nom_x, double *delta_x, double *out_1893036443978799118) {
  err_fun(nom_x, delta_x, out_1893036443978799118);
}
void pose_inv_err_fun(double *nom_x, double *true_x, double *out_7701607591979611413) {
  inv_err_fun(nom_x, true_x, out_7701607591979611413);
}
void pose_H_mod_fun(double *state, double *out_7959519637984641287) {
  H_mod_fun(state, out_7959519637984641287);
}
void pose_f_fun(double *state, double dt, double *out_2936840769919160614) {
  f_fun(state,  dt, out_2936840769919160614);
}
void pose_F_fun(double *state, double dt, double *out_8769824835865985625) {
  F_fun(state,  dt, out_8769824835865985625);
}
void pose_h_4(double *state, double *unused, double *out_2890287364231407347) {
  h_4(state, unused, out_2890287364231407347);
}
void pose_H_4(double *state, double *unused, double *out_7213002356933961076) {
  H_4(state, unused, out_7213002356933961076);
}
void pose_h_10(double *state, double *unused, double *out_3769974600857698733) {
  h_10(state, unused, out_3769974600857698733);
}
void pose_H_10(double *state, double *unused, double *out_6605192533179427769) {
  H_10(state, unused, out_6605192533179427769);
}
void pose_h_13(double *state, double *unused, double *out_3260218233696027772) {
  h_13(state, unused, out_3260218233696027772);
}
void pose_H_13(double *state, double *unused, double *out_8021467891443257739) {
  H_13(state, unused, out_8021467891443257739);
}
void pose_h_14(double *state, double *unused, double *out_8209566563057297468) {
  h_14(state, unused, out_8209566563057297468);
}
void pose_H_14(double *state, double *unused, double *out_7270500860436106011) {
  H_14(state, unused, out_7270500860436106011);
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

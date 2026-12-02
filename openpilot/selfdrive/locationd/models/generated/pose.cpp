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
void err_fun(double *nom_x, double *delta_x, double *out_7072151741544717739) {
   out_7072151741544717739[0] = delta_x[0] + nom_x[0];
   out_7072151741544717739[1] = delta_x[1] + nom_x[1];
   out_7072151741544717739[2] = delta_x[2] + nom_x[2];
   out_7072151741544717739[3] = delta_x[3] + nom_x[3];
   out_7072151741544717739[4] = delta_x[4] + nom_x[4];
   out_7072151741544717739[5] = delta_x[5] + nom_x[5];
   out_7072151741544717739[6] = delta_x[6] + nom_x[6];
   out_7072151741544717739[7] = delta_x[7] + nom_x[7];
   out_7072151741544717739[8] = delta_x[8] + nom_x[8];
   out_7072151741544717739[9] = delta_x[9] + nom_x[9];
   out_7072151741544717739[10] = delta_x[10] + nom_x[10];
   out_7072151741544717739[11] = delta_x[11] + nom_x[11];
   out_7072151741544717739[12] = delta_x[12] + nom_x[12];
   out_7072151741544717739[13] = delta_x[13] + nom_x[13];
   out_7072151741544717739[14] = delta_x[14] + nom_x[14];
   out_7072151741544717739[15] = delta_x[15] + nom_x[15];
   out_7072151741544717739[16] = delta_x[16] + nom_x[16];
   out_7072151741544717739[17] = delta_x[17] + nom_x[17];
}
void inv_err_fun(double *nom_x, double *true_x, double *out_7679674135364489856) {
   out_7679674135364489856[0] = -nom_x[0] + true_x[0];
   out_7679674135364489856[1] = -nom_x[1] + true_x[1];
   out_7679674135364489856[2] = -nom_x[2] + true_x[2];
   out_7679674135364489856[3] = -nom_x[3] + true_x[3];
   out_7679674135364489856[4] = -nom_x[4] + true_x[4];
   out_7679674135364489856[5] = -nom_x[5] + true_x[5];
   out_7679674135364489856[6] = -nom_x[6] + true_x[6];
   out_7679674135364489856[7] = -nom_x[7] + true_x[7];
   out_7679674135364489856[8] = -nom_x[8] + true_x[8];
   out_7679674135364489856[9] = -nom_x[9] + true_x[9];
   out_7679674135364489856[10] = -nom_x[10] + true_x[10];
   out_7679674135364489856[11] = -nom_x[11] + true_x[11];
   out_7679674135364489856[12] = -nom_x[12] + true_x[12];
   out_7679674135364489856[13] = -nom_x[13] + true_x[13];
   out_7679674135364489856[14] = -nom_x[14] + true_x[14];
   out_7679674135364489856[15] = -nom_x[15] + true_x[15];
   out_7679674135364489856[16] = -nom_x[16] + true_x[16];
   out_7679674135364489856[17] = -nom_x[17] + true_x[17];
}
void H_mod_fun(double *state, double *out_1438157598278642218) {
   out_1438157598278642218[0] = 1.0;
   out_1438157598278642218[1] = 0.0;
   out_1438157598278642218[2] = 0.0;
   out_1438157598278642218[3] = 0.0;
   out_1438157598278642218[4] = 0.0;
   out_1438157598278642218[5] = 0.0;
   out_1438157598278642218[6] = 0.0;
   out_1438157598278642218[7] = 0.0;
   out_1438157598278642218[8] = 0.0;
   out_1438157598278642218[9] = 0.0;
   out_1438157598278642218[10] = 0.0;
   out_1438157598278642218[11] = 0.0;
   out_1438157598278642218[12] = 0.0;
   out_1438157598278642218[13] = 0.0;
   out_1438157598278642218[14] = 0.0;
   out_1438157598278642218[15] = 0.0;
   out_1438157598278642218[16] = 0.0;
   out_1438157598278642218[17] = 0.0;
   out_1438157598278642218[18] = 0.0;
   out_1438157598278642218[19] = 1.0;
   out_1438157598278642218[20] = 0.0;
   out_1438157598278642218[21] = 0.0;
   out_1438157598278642218[22] = 0.0;
   out_1438157598278642218[23] = 0.0;
   out_1438157598278642218[24] = 0.0;
   out_1438157598278642218[25] = 0.0;
   out_1438157598278642218[26] = 0.0;
   out_1438157598278642218[27] = 0.0;
   out_1438157598278642218[28] = 0.0;
   out_1438157598278642218[29] = 0.0;
   out_1438157598278642218[30] = 0.0;
   out_1438157598278642218[31] = 0.0;
   out_1438157598278642218[32] = 0.0;
   out_1438157598278642218[33] = 0.0;
   out_1438157598278642218[34] = 0.0;
   out_1438157598278642218[35] = 0.0;
   out_1438157598278642218[36] = 0.0;
   out_1438157598278642218[37] = 0.0;
   out_1438157598278642218[38] = 1.0;
   out_1438157598278642218[39] = 0.0;
   out_1438157598278642218[40] = 0.0;
   out_1438157598278642218[41] = 0.0;
   out_1438157598278642218[42] = 0.0;
   out_1438157598278642218[43] = 0.0;
   out_1438157598278642218[44] = 0.0;
   out_1438157598278642218[45] = 0.0;
   out_1438157598278642218[46] = 0.0;
   out_1438157598278642218[47] = 0.0;
   out_1438157598278642218[48] = 0.0;
   out_1438157598278642218[49] = 0.0;
   out_1438157598278642218[50] = 0.0;
   out_1438157598278642218[51] = 0.0;
   out_1438157598278642218[52] = 0.0;
   out_1438157598278642218[53] = 0.0;
   out_1438157598278642218[54] = 0.0;
   out_1438157598278642218[55] = 0.0;
   out_1438157598278642218[56] = 0.0;
   out_1438157598278642218[57] = 1.0;
   out_1438157598278642218[58] = 0.0;
   out_1438157598278642218[59] = 0.0;
   out_1438157598278642218[60] = 0.0;
   out_1438157598278642218[61] = 0.0;
   out_1438157598278642218[62] = 0.0;
   out_1438157598278642218[63] = 0.0;
   out_1438157598278642218[64] = 0.0;
   out_1438157598278642218[65] = 0.0;
   out_1438157598278642218[66] = 0.0;
   out_1438157598278642218[67] = 0.0;
   out_1438157598278642218[68] = 0.0;
   out_1438157598278642218[69] = 0.0;
   out_1438157598278642218[70] = 0.0;
   out_1438157598278642218[71] = 0.0;
   out_1438157598278642218[72] = 0.0;
   out_1438157598278642218[73] = 0.0;
   out_1438157598278642218[74] = 0.0;
   out_1438157598278642218[75] = 0.0;
   out_1438157598278642218[76] = 1.0;
   out_1438157598278642218[77] = 0.0;
   out_1438157598278642218[78] = 0.0;
   out_1438157598278642218[79] = 0.0;
   out_1438157598278642218[80] = 0.0;
   out_1438157598278642218[81] = 0.0;
   out_1438157598278642218[82] = 0.0;
   out_1438157598278642218[83] = 0.0;
   out_1438157598278642218[84] = 0.0;
   out_1438157598278642218[85] = 0.0;
   out_1438157598278642218[86] = 0.0;
   out_1438157598278642218[87] = 0.0;
   out_1438157598278642218[88] = 0.0;
   out_1438157598278642218[89] = 0.0;
   out_1438157598278642218[90] = 0.0;
   out_1438157598278642218[91] = 0.0;
   out_1438157598278642218[92] = 0.0;
   out_1438157598278642218[93] = 0.0;
   out_1438157598278642218[94] = 0.0;
   out_1438157598278642218[95] = 1.0;
   out_1438157598278642218[96] = 0.0;
   out_1438157598278642218[97] = 0.0;
   out_1438157598278642218[98] = 0.0;
   out_1438157598278642218[99] = 0.0;
   out_1438157598278642218[100] = 0.0;
   out_1438157598278642218[101] = 0.0;
   out_1438157598278642218[102] = 0.0;
   out_1438157598278642218[103] = 0.0;
   out_1438157598278642218[104] = 0.0;
   out_1438157598278642218[105] = 0.0;
   out_1438157598278642218[106] = 0.0;
   out_1438157598278642218[107] = 0.0;
   out_1438157598278642218[108] = 0.0;
   out_1438157598278642218[109] = 0.0;
   out_1438157598278642218[110] = 0.0;
   out_1438157598278642218[111] = 0.0;
   out_1438157598278642218[112] = 0.0;
   out_1438157598278642218[113] = 0.0;
   out_1438157598278642218[114] = 1.0;
   out_1438157598278642218[115] = 0.0;
   out_1438157598278642218[116] = 0.0;
   out_1438157598278642218[117] = 0.0;
   out_1438157598278642218[118] = 0.0;
   out_1438157598278642218[119] = 0.0;
   out_1438157598278642218[120] = 0.0;
   out_1438157598278642218[121] = 0.0;
   out_1438157598278642218[122] = 0.0;
   out_1438157598278642218[123] = 0.0;
   out_1438157598278642218[124] = 0.0;
   out_1438157598278642218[125] = 0.0;
   out_1438157598278642218[126] = 0.0;
   out_1438157598278642218[127] = 0.0;
   out_1438157598278642218[128] = 0.0;
   out_1438157598278642218[129] = 0.0;
   out_1438157598278642218[130] = 0.0;
   out_1438157598278642218[131] = 0.0;
   out_1438157598278642218[132] = 0.0;
   out_1438157598278642218[133] = 1.0;
   out_1438157598278642218[134] = 0.0;
   out_1438157598278642218[135] = 0.0;
   out_1438157598278642218[136] = 0.0;
   out_1438157598278642218[137] = 0.0;
   out_1438157598278642218[138] = 0.0;
   out_1438157598278642218[139] = 0.0;
   out_1438157598278642218[140] = 0.0;
   out_1438157598278642218[141] = 0.0;
   out_1438157598278642218[142] = 0.0;
   out_1438157598278642218[143] = 0.0;
   out_1438157598278642218[144] = 0.0;
   out_1438157598278642218[145] = 0.0;
   out_1438157598278642218[146] = 0.0;
   out_1438157598278642218[147] = 0.0;
   out_1438157598278642218[148] = 0.0;
   out_1438157598278642218[149] = 0.0;
   out_1438157598278642218[150] = 0.0;
   out_1438157598278642218[151] = 0.0;
   out_1438157598278642218[152] = 1.0;
   out_1438157598278642218[153] = 0.0;
   out_1438157598278642218[154] = 0.0;
   out_1438157598278642218[155] = 0.0;
   out_1438157598278642218[156] = 0.0;
   out_1438157598278642218[157] = 0.0;
   out_1438157598278642218[158] = 0.0;
   out_1438157598278642218[159] = 0.0;
   out_1438157598278642218[160] = 0.0;
   out_1438157598278642218[161] = 0.0;
   out_1438157598278642218[162] = 0.0;
   out_1438157598278642218[163] = 0.0;
   out_1438157598278642218[164] = 0.0;
   out_1438157598278642218[165] = 0.0;
   out_1438157598278642218[166] = 0.0;
   out_1438157598278642218[167] = 0.0;
   out_1438157598278642218[168] = 0.0;
   out_1438157598278642218[169] = 0.0;
   out_1438157598278642218[170] = 0.0;
   out_1438157598278642218[171] = 1.0;
   out_1438157598278642218[172] = 0.0;
   out_1438157598278642218[173] = 0.0;
   out_1438157598278642218[174] = 0.0;
   out_1438157598278642218[175] = 0.0;
   out_1438157598278642218[176] = 0.0;
   out_1438157598278642218[177] = 0.0;
   out_1438157598278642218[178] = 0.0;
   out_1438157598278642218[179] = 0.0;
   out_1438157598278642218[180] = 0.0;
   out_1438157598278642218[181] = 0.0;
   out_1438157598278642218[182] = 0.0;
   out_1438157598278642218[183] = 0.0;
   out_1438157598278642218[184] = 0.0;
   out_1438157598278642218[185] = 0.0;
   out_1438157598278642218[186] = 0.0;
   out_1438157598278642218[187] = 0.0;
   out_1438157598278642218[188] = 0.0;
   out_1438157598278642218[189] = 0.0;
   out_1438157598278642218[190] = 1.0;
   out_1438157598278642218[191] = 0.0;
   out_1438157598278642218[192] = 0.0;
   out_1438157598278642218[193] = 0.0;
   out_1438157598278642218[194] = 0.0;
   out_1438157598278642218[195] = 0.0;
   out_1438157598278642218[196] = 0.0;
   out_1438157598278642218[197] = 0.0;
   out_1438157598278642218[198] = 0.0;
   out_1438157598278642218[199] = 0.0;
   out_1438157598278642218[200] = 0.0;
   out_1438157598278642218[201] = 0.0;
   out_1438157598278642218[202] = 0.0;
   out_1438157598278642218[203] = 0.0;
   out_1438157598278642218[204] = 0.0;
   out_1438157598278642218[205] = 0.0;
   out_1438157598278642218[206] = 0.0;
   out_1438157598278642218[207] = 0.0;
   out_1438157598278642218[208] = 0.0;
   out_1438157598278642218[209] = 1.0;
   out_1438157598278642218[210] = 0.0;
   out_1438157598278642218[211] = 0.0;
   out_1438157598278642218[212] = 0.0;
   out_1438157598278642218[213] = 0.0;
   out_1438157598278642218[214] = 0.0;
   out_1438157598278642218[215] = 0.0;
   out_1438157598278642218[216] = 0.0;
   out_1438157598278642218[217] = 0.0;
   out_1438157598278642218[218] = 0.0;
   out_1438157598278642218[219] = 0.0;
   out_1438157598278642218[220] = 0.0;
   out_1438157598278642218[221] = 0.0;
   out_1438157598278642218[222] = 0.0;
   out_1438157598278642218[223] = 0.0;
   out_1438157598278642218[224] = 0.0;
   out_1438157598278642218[225] = 0.0;
   out_1438157598278642218[226] = 0.0;
   out_1438157598278642218[227] = 0.0;
   out_1438157598278642218[228] = 1.0;
   out_1438157598278642218[229] = 0.0;
   out_1438157598278642218[230] = 0.0;
   out_1438157598278642218[231] = 0.0;
   out_1438157598278642218[232] = 0.0;
   out_1438157598278642218[233] = 0.0;
   out_1438157598278642218[234] = 0.0;
   out_1438157598278642218[235] = 0.0;
   out_1438157598278642218[236] = 0.0;
   out_1438157598278642218[237] = 0.0;
   out_1438157598278642218[238] = 0.0;
   out_1438157598278642218[239] = 0.0;
   out_1438157598278642218[240] = 0.0;
   out_1438157598278642218[241] = 0.0;
   out_1438157598278642218[242] = 0.0;
   out_1438157598278642218[243] = 0.0;
   out_1438157598278642218[244] = 0.0;
   out_1438157598278642218[245] = 0.0;
   out_1438157598278642218[246] = 0.0;
   out_1438157598278642218[247] = 1.0;
   out_1438157598278642218[248] = 0.0;
   out_1438157598278642218[249] = 0.0;
   out_1438157598278642218[250] = 0.0;
   out_1438157598278642218[251] = 0.0;
   out_1438157598278642218[252] = 0.0;
   out_1438157598278642218[253] = 0.0;
   out_1438157598278642218[254] = 0.0;
   out_1438157598278642218[255] = 0.0;
   out_1438157598278642218[256] = 0.0;
   out_1438157598278642218[257] = 0.0;
   out_1438157598278642218[258] = 0.0;
   out_1438157598278642218[259] = 0.0;
   out_1438157598278642218[260] = 0.0;
   out_1438157598278642218[261] = 0.0;
   out_1438157598278642218[262] = 0.0;
   out_1438157598278642218[263] = 0.0;
   out_1438157598278642218[264] = 0.0;
   out_1438157598278642218[265] = 0.0;
   out_1438157598278642218[266] = 1.0;
   out_1438157598278642218[267] = 0.0;
   out_1438157598278642218[268] = 0.0;
   out_1438157598278642218[269] = 0.0;
   out_1438157598278642218[270] = 0.0;
   out_1438157598278642218[271] = 0.0;
   out_1438157598278642218[272] = 0.0;
   out_1438157598278642218[273] = 0.0;
   out_1438157598278642218[274] = 0.0;
   out_1438157598278642218[275] = 0.0;
   out_1438157598278642218[276] = 0.0;
   out_1438157598278642218[277] = 0.0;
   out_1438157598278642218[278] = 0.0;
   out_1438157598278642218[279] = 0.0;
   out_1438157598278642218[280] = 0.0;
   out_1438157598278642218[281] = 0.0;
   out_1438157598278642218[282] = 0.0;
   out_1438157598278642218[283] = 0.0;
   out_1438157598278642218[284] = 0.0;
   out_1438157598278642218[285] = 1.0;
   out_1438157598278642218[286] = 0.0;
   out_1438157598278642218[287] = 0.0;
   out_1438157598278642218[288] = 0.0;
   out_1438157598278642218[289] = 0.0;
   out_1438157598278642218[290] = 0.0;
   out_1438157598278642218[291] = 0.0;
   out_1438157598278642218[292] = 0.0;
   out_1438157598278642218[293] = 0.0;
   out_1438157598278642218[294] = 0.0;
   out_1438157598278642218[295] = 0.0;
   out_1438157598278642218[296] = 0.0;
   out_1438157598278642218[297] = 0.0;
   out_1438157598278642218[298] = 0.0;
   out_1438157598278642218[299] = 0.0;
   out_1438157598278642218[300] = 0.0;
   out_1438157598278642218[301] = 0.0;
   out_1438157598278642218[302] = 0.0;
   out_1438157598278642218[303] = 0.0;
   out_1438157598278642218[304] = 1.0;
   out_1438157598278642218[305] = 0.0;
   out_1438157598278642218[306] = 0.0;
   out_1438157598278642218[307] = 0.0;
   out_1438157598278642218[308] = 0.0;
   out_1438157598278642218[309] = 0.0;
   out_1438157598278642218[310] = 0.0;
   out_1438157598278642218[311] = 0.0;
   out_1438157598278642218[312] = 0.0;
   out_1438157598278642218[313] = 0.0;
   out_1438157598278642218[314] = 0.0;
   out_1438157598278642218[315] = 0.0;
   out_1438157598278642218[316] = 0.0;
   out_1438157598278642218[317] = 0.0;
   out_1438157598278642218[318] = 0.0;
   out_1438157598278642218[319] = 0.0;
   out_1438157598278642218[320] = 0.0;
   out_1438157598278642218[321] = 0.0;
   out_1438157598278642218[322] = 0.0;
   out_1438157598278642218[323] = 1.0;
}
void f_fun(double *state, double dt, double *out_2878354143045431254) {
   out_2878354143045431254[0] = atan2((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), -(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]));
   out_2878354143045431254[1] = asin(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]));
   out_2878354143045431254[2] = atan2(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), -(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]));
   out_2878354143045431254[3] = dt*state[12] + state[3];
   out_2878354143045431254[4] = dt*state[13] + state[4];
   out_2878354143045431254[5] = dt*state[14] + state[5];
   out_2878354143045431254[6] = state[6];
   out_2878354143045431254[7] = state[7];
   out_2878354143045431254[8] = state[8];
   out_2878354143045431254[9] = state[9];
   out_2878354143045431254[10] = state[10];
   out_2878354143045431254[11] = state[11];
   out_2878354143045431254[12] = state[12];
   out_2878354143045431254[13] = state[13];
   out_2878354143045431254[14] = state[14];
   out_2878354143045431254[15] = state[15];
   out_2878354143045431254[16] = state[16];
   out_2878354143045431254[17] = state[17];
}
void F_fun(double *state, double dt, double *out_9167467126176669203) {
   out_9167467126176669203[0] = ((-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*cos(state[0])*cos(state[1]) - sin(state[0])*cos(dt*state[6])*cos(dt*state[7])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + ((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*cos(state[0])*cos(state[1]) - sin(dt*state[6])*sin(state[0])*cos(dt*state[7])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_9167467126176669203[1] = ((-sin(dt*state[6])*sin(dt*state[8]) - sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*cos(state[1]) - (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*sin(state[1]) - sin(state[1])*cos(dt*state[6])*cos(dt*state[7])*cos(state[0]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*sin(state[1]) + (-sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) + sin(dt*state[8])*cos(dt*state[6]))*cos(state[1]) - sin(dt*state[6])*sin(state[1])*cos(dt*state[7])*cos(state[0]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_9167467126176669203[2] = 0;
   out_9167467126176669203[3] = 0;
   out_9167467126176669203[4] = 0;
   out_9167467126176669203[5] = 0;
   out_9167467126176669203[6] = (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(dt*cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*sin(dt*state[8]) - dt*sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-dt*sin(dt*state[6])*cos(dt*state[8]) + dt*sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) - dt*cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (dt*sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_9167467126176669203[7] = (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[6])*sin(dt*state[7])*cos(state[0])*cos(state[1]) + dt*sin(dt*state[6])*sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) - dt*sin(dt*state[6])*sin(state[1])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[7])*cos(dt*state[6])*cos(state[0])*cos(state[1]) + dt*sin(dt*state[8])*sin(state[0])*cos(dt*state[6])*cos(dt*state[7])*cos(state[1]) - dt*sin(state[1])*cos(dt*state[6])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_9167467126176669203[8] = ((dt*sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + dt*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (dt*sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + ((dt*sin(dt*state[6])*sin(dt*state[8]) + dt*sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*cos(dt*state[8]) + dt*sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_9167467126176669203[9] = 0;
   out_9167467126176669203[10] = 0;
   out_9167467126176669203[11] = 0;
   out_9167467126176669203[12] = 0;
   out_9167467126176669203[13] = 0;
   out_9167467126176669203[14] = 0;
   out_9167467126176669203[15] = 0;
   out_9167467126176669203[16] = 0;
   out_9167467126176669203[17] = 0;
   out_9167467126176669203[18] = (-sin(dt*state[7])*sin(state[0])*cos(state[1]) - sin(dt*state[8])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_9167467126176669203[19] = (-sin(dt*state[7])*sin(state[1])*cos(state[0]) + sin(dt*state[8])*sin(state[0])*sin(state[1])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_9167467126176669203[20] = 0;
   out_9167467126176669203[21] = 0;
   out_9167467126176669203[22] = 0;
   out_9167467126176669203[23] = 0;
   out_9167467126176669203[24] = 0;
   out_9167467126176669203[25] = (dt*sin(dt*state[7])*sin(dt*state[8])*sin(state[0])*cos(state[1]) - dt*sin(dt*state[7])*sin(state[1])*cos(dt*state[8]) + dt*cos(dt*state[7])*cos(state[0])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_9167467126176669203[26] = (-dt*sin(dt*state[8])*sin(state[1])*cos(dt*state[7]) - dt*sin(state[0])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_9167467126176669203[27] = 0;
   out_9167467126176669203[28] = 0;
   out_9167467126176669203[29] = 0;
   out_9167467126176669203[30] = 0;
   out_9167467126176669203[31] = 0;
   out_9167467126176669203[32] = 0;
   out_9167467126176669203[33] = 0;
   out_9167467126176669203[34] = 0;
   out_9167467126176669203[35] = 0;
   out_9167467126176669203[36] = ((sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[7]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[7]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_9167467126176669203[37] = (-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(-sin(dt*state[7])*sin(state[2])*cos(state[0])*cos(state[1]) + sin(dt*state[8])*sin(state[0])*sin(state[2])*cos(dt*state[7])*cos(state[1]) - sin(state[1])*sin(state[2])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*(-sin(dt*state[7])*cos(state[0])*cos(state[1])*cos(state[2]) + sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1])*cos(state[2]) - sin(state[1])*cos(dt*state[7])*cos(dt*state[8])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_9167467126176669203[38] = ((-sin(state[0])*sin(state[2]) - sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (-sin(state[0])*sin(state[1])*sin(state[2]) - cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_9167467126176669203[39] = 0;
   out_9167467126176669203[40] = 0;
   out_9167467126176669203[41] = 0;
   out_9167467126176669203[42] = 0;
   out_9167467126176669203[43] = (-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(dt*(sin(state[0])*cos(state[2]) - sin(state[1])*sin(state[2])*cos(state[0]))*cos(dt*state[7]) - dt*(sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[7])*sin(dt*state[8]) - dt*sin(dt*state[7])*sin(state[2])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*(dt*(-sin(state[0])*sin(state[2]) - sin(state[1])*cos(state[0])*cos(state[2]))*cos(dt*state[7]) - dt*(sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[7])*sin(dt*state[8]) - dt*sin(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_9167467126176669203[44] = (dt*(sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*cos(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*sin(state[2])*cos(dt*state[7])*cos(state[1]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + (dt*(sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*cos(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[7])*cos(state[1])*cos(state[2]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_9167467126176669203[45] = 0;
   out_9167467126176669203[46] = 0;
   out_9167467126176669203[47] = 0;
   out_9167467126176669203[48] = 0;
   out_9167467126176669203[49] = 0;
   out_9167467126176669203[50] = 0;
   out_9167467126176669203[51] = 0;
   out_9167467126176669203[52] = 0;
   out_9167467126176669203[53] = 0;
   out_9167467126176669203[54] = 0;
   out_9167467126176669203[55] = 0;
   out_9167467126176669203[56] = 0;
   out_9167467126176669203[57] = 1;
   out_9167467126176669203[58] = 0;
   out_9167467126176669203[59] = 0;
   out_9167467126176669203[60] = 0;
   out_9167467126176669203[61] = 0;
   out_9167467126176669203[62] = 0;
   out_9167467126176669203[63] = 0;
   out_9167467126176669203[64] = 0;
   out_9167467126176669203[65] = 0;
   out_9167467126176669203[66] = dt;
   out_9167467126176669203[67] = 0;
   out_9167467126176669203[68] = 0;
   out_9167467126176669203[69] = 0;
   out_9167467126176669203[70] = 0;
   out_9167467126176669203[71] = 0;
   out_9167467126176669203[72] = 0;
   out_9167467126176669203[73] = 0;
   out_9167467126176669203[74] = 0;
   out_9167467126176669203[75] = 0;
   out_9167467126176669203[76] = 1;
   out_9167467126176669203[77] = 0;
   out_9167467126176669203[78] = 0;
   out_9167467126176669203[79] = 0;
   out_9167467126176669203[80] = 0;
   out_9167467126176669203[81] = 0;
   out_9167467126176669203[82] = 0;
   out_9167467126176669203[83] = 0;
   out_9167467126176669203[84] = 0;
   out_9167467126176669203[85] = dt;
   out_9167467126176669203[86] = 0;
   out_9167467126176669203[87] = 0;
   out_9167467126176669203[88] = 0;
   out_9167467126176669203[89] = 0;
   out_9167467126176669203[90] = 0;
   out_9167467126176669203[91] = 0;
   out_9167467126176669203[92] = 0;
   out_9167467126176669203[93] = 0;
   out_9167467126176669203[94] = 0;
   out_9167467126176669203[95] = 1;
   out_9167467126176669203[96] = 0;
   out_9167467126176669203[97] = 0;
   out_9167467126176669203[98] = 0;
   out_9167467126176669203[99] = 0;
   out_9167467126176669203[100] = 0;
   out_9167467126176669203[101] = 0;
   out_9167467126176669203[102] = 0;
   out_9167467126176669203[103] = 0;
   out_9167467126176669203[104] = dt;
   out_9167467126176669203[105] = 0;
   out_9167467126176669203[106] = 0;
   out_9167467126176669203[107] = 0;
   out_9167467126176669203[108] = 0;
   out_9167467126176669203[109] = 0;
   out_9167467126176669203[110] = 0;
   out_9167467126176669203[111] = 0;
   out_9167467126176669203[112] = 0;
   out_9167467126176669203[113] = 0;
   out_9167467126176669203[114] = 1;
   out_9167467126176669203[115] = 0;
   out_9167467126176669203[116] = 0;
   out_9167467126176669203[117] = 0;
   out_9167467126176669203[118] = 0;
   out_9167467126176669203[119] = 0;
   out_9167467126176669203[120] = 0;
   out_9167467126176669203[121] = 0;
   out_9167467126176669203[122] = 0;
   out_9167467126176669203[123] = 0;
   out_9167467126176669203[124] = 0;
   out_9167467126176669203[125] = 0;
   out_9167467126176669203[126] = 0;
   out_9167467126176669203[127] = 0;
   out_9167467126176669203[128] = 0;
   out_9167467126176669203[129] = 0;
   out_9167467126176669203[130] = 0;
   out_9167467126176669203[131] = 0;
   out_9167467126176669203[132] = 0;
   out_9167467126176669203[133] = 1;
   out_9167467126176669203[134] = 0;
   out_9167467126176669203[135] = 0;
   out_9167467126176669203[136] = 0;
   out_9167467126176669203[137] = 0;
   out_9167467126176669203[138] = 0;
   out_9167467126176669203[139] = 0;
   out_9167467126176669203[140] = 0;
   out_9167467126176669203[141] = 0;
   out_9167467126176669203[142] = 0;
   out_9167467126176669203[143] = 0;
   out_9167467126176669203[144] = 0;
   out_9167467126176669203[145] = 0;
   out_9167467126176669203[146] = 0;
   out_9167467126176669203[147] = 0;
   out_9167467126176669203[148] = 0;
   out_9167467126176669203[149] = 0;
   out_9167467126176669203[150] = 0;
   out_9167467126176669203[151] = 0;
   out_9167467126176669203[152] = 1;
   out_9167467126176669203[153] = 0;
   out_9167467126176669203[154] = 0;
   out_9167467126176669203[155] = 0;
   out_9167467126176669203[156] = 0;
   out_9167467126176669203[157] = 0;
   out_9167467126176669203[158] = 0;
   out_9167467126176669203[159] = 0;
   out_9167467126176669203[160] = 0;
   out_9167467126176669203[161] = 0;
   out_9167467126176669203[162] = 0;
   out_9167467126176669203[163] = 0;
   out_9167467126176669203[164] = 0;
   out_9167467126176669203[165] = 0;
   out_9167467126176669203[166] = 0;
   out_9167467126176669203[167] = 0;
   out_9167467126176669203[168] = 0;
   out_9167467126176669203[169] = 0;
   out_9167467126176669203[170] = 0;
   out_9167467126176669203[171] = 1;
   out_9167467126176669203[172] = 0;
   out_9167467126176669203[173] = 0;
   out_9167467126176669203[174] = 0;
   out_9167467126176669203[175] = 0;
   out_9167467126176669203[176] = 0;
   out_9167467126176669203[177] = 0;
   out_9167467126176669203[178] = 0;
   out_9167467126176669203[179] = 0;
   out_9167467126176669203[180] = 0;
   out_9167467126176669203[181] = 0;
   out_9167467126176669203[182] = 0;
   out_9167467126176669203[183] = 0;
   out_9167467126176669203[184] = 0;
   out_9167467126176669203[185] = 0;
   out_9167467126176669203[186] = 0;
   out_9167467126176669203[187] = 0;
   out_9167467126176669203[188] = 0;
   out_9167467126176669203[189] = 0;
   out_9167467126176669203[190] = 1;
   out_9167467126176669203[191] = 0;
   out_9167467126176669203[192] = 0;
   out_9167467126176669203[193] = 0;
   out_9167467126176669203[194] = 0;
   out_9167467126176669203[195] = 0;
   out_9167467126176669203[196] = 0;
   out_9167467126176669203[197] = 0;
   out_9167467126176669203[198] = 0;
   out_9167467126176669203[199] = 0;
   out_9167467126176669203[200] = 0;
   out_9167467126176669203[201] = 0;
   out_9167467126176669203[202] = 0;
   out_9167467126176669203[203] = 0;
   out_9167467126176669203[204] = 0;
   out_9167467126176669203[205] = 0;
   out_9167467126176669203[206] = 0;
   out_9167467126176669203[207] = 0;
   out_9167467126176669203[208] = 0;
   out_9167467126176669203[209] = 1;
   out_9167467126176669203[210] = 0;
   out_9167467126176669203[211] = 0;
   out_9167467126176669203[212] = 0;
   out_9167467126176669203[213] = 0;
   out_9167467126176669203[214] = 0;
   out_9167467126176669203[215] = 0;
   out_9167467126176669203[216] = 0;
   out_9167467126176669203[217] = 0;
   out_9167467126176669203[218] = 0;
   out_9167467126176669203[219] = 0;
   out_9167467126176669203[220] = 0;
   out_9167467126176669203[221] = 0;
   out_9167467126176669203[222] = 0;
   out_9167467126176669203[223] = 0;
   out_9167467126176669203[224] = 0;
   out_9167467126176669203[225] = 0;
   out_9167467126176669203[226] = 0;
   out_9167467126176669203[227] = 0;
   out_9167467126176669203[228] = 1;
   out_9167467126176669203[229] = 0;
   out_9167467126176669203[230] = 0;
   out_9167467126176669203[231] = 0;
   out_9167467126176669203[232] = 0;
   out_9167467126176669203[233] = 0;
   out_9167467126176669203[234] = 0;
   out_9167467126176669203[235] = 0;
   out_9167467126176669203[236] = 0;
   out_9167467126176669203[237] = 0;
   out_9167467126176669203[238] = 0;
   out_9167467126176669203[239] = 0;
   out_9167467126176669203[240] = 0;
   out_9167467126176669203[241] = 0;
   out_9167467126176669203[242] = 0;
   out_9167467126176669203[243] = 0;
   out_9167467126176669203[244] = 0;
   out_9167467126176669203[245] = 0;
   out_9167467126176669203[246] = 0;
   out_9167467126176669203[247] = 1;
   out_9167467126176669203[248] = 0;
   out_9167467126176669203[249] = 0;
   out_9167467126176669203[250] = 0;
   out_9167467126176669203[251] = 0;
   out_9167467126176669203[252] = 0;
   out_9167467126176669203[253] = 0;
   out_9167467126176669203[254] = 0;
   out_9167467126176669203[255] = 0;
   out_9167467126176669203[256] = 0;
   out_9167467126176669203[257] = 0;
   out_9167467126176669203[258] = 0;
   out_9167467126176669203[259] = 0;
   out_9167467126176669203[260] = 0;
   out_9167467126176669203[261] = 0;
   out_9167467126176669203[262] = 0;
   out_9167467126176669203[263] = 0;
   out_9167467126176669203[264] = 0;
   out_9167467126176669203[265] = 0;
   out_9167467126176669203[266] = 1;
   out_9167467126176669203[267] = 0;
   out_9167467126176669203[268] = 0;
   out_9167467126176669203[269] = 0;
   out_9167467126176669203[270] = 0;
   out_9167467126176669203[271] = 0;
   out_9167467126176669203[272] = 0;
   out_9167467126176669203[273] = 0;
   out_9167467126176669203[274] = 0;
   out_9167467126176669203[275] = 0;
   out_9167467126176669203[276] = 0;
   out_9167467126176669203[277] = 0;
   out_9167467126176669203[278] = 0;
   out_9167467126176669203[279] = 0;
   out_9167467126176669203[280] = 0;
   out_9167467126176669203[281] = 0;
   out_9167467126176669203[282] = 0;
   out_9167467126176669203[283] = 0;
   out_9167467126176669203[284] = 0;
   out_9167467126176669203[285] = 1;
   out_9167467126176669203[286] = 0;
   out_9167467126176669203[287] = 0;
   out_9167467126176669203[288] = 0;
   out_9167467126176669203[289] = 0;
   out_9167467126176669203[290] = 0;
   out_9167467126176669203[291] = 0;
   out_9167467126176669203[292] = 0;
   out_9167467126176669203[293] = 0;
   out_9167467126176669203[294] = 0;
   out_9167467126176669203[295] = 0;
   out_9167467126176669203[296] = 0;
   out_9167467126176669203[297] = 0;
   out_9167467126176669203[298] = 0;
   out_9167467126176669203[299] = 0;
   out_9167467126176669203[300] = 0;
   out_9167467126176669203[301] = 0;
   out_9167467126176669203[302] = 0;
   out_9167467126176669203[303] = 0;
   out_9167467126176669203[304] = 1;
   out_9167467126176669203[305] = 0;
   out_9167467126176669203[306] = 0;
   out_9167467126176669203[307] = 0;
   out_9167467126176669203[308] = 0;
   out_9167467126176669203[309] = 0;
   out_9167467126176669203[310] = 0;
   out_9167467126176669203[311] = 0;
   out_9167467126176669203[312] = 0;
   out_9167467126176669203[313] = 0;
   out_9167467126176669203[314] = 0;
   out_9167467126176669203[315] = 0;
   out_9167467126176669203[316] = 0;
   out_9167467126176669203[317] = 0;
   out_9167467126176669203[318] = 0;
   out_9167467126176669203[319] = 0;
   out_9167467126176669203[320] = 0;
   out_9167467126176669203[321] = 0;
   out_9167467126176669203[322] = 0;
   out_9167467126176669203[323] = 1;
}
void h_4(double *state, double *unused, double *out_2282502399296109745) {
   out_2282502399296109745[0] = state[6] + state[9];
   out_2282502399296109745[1] = state[7] + state[10];
   out_2282502399296109745[2] = state[8] + state[11];
}
void H_4(double *state, double *unused, double *out_8064224809373088056) {
   out_8064224809373088056[0] = 0;
   out_8064224809373088056[1] = 0;
   out_8064224809373088056[2] = 0;
   out_8064224809373088056[3] = 0;
   out_8064224809373088056[4] = 0;
   out_8064224809373088056[5] = 0;
   out_8064224809373088056[6] = 1;
   out_8064224809373088056[7] = 0;
   out_8064224809373088056[8] = 0;
   out_8064224809373088056[9] = 1;
   out_8064224809373088056[10] = 0;
   out_8064224809373088056[11] = 0;
   out_8064224809373088056[12] = 0;
   out_8064224809373088056[13] = 0;
   out_8064224809373088056[14] = 0;
   out_8064224809373088056[15] = 0;
   out_8064224809373088056[16] = 0;
   out_8064224809373088056[17] = 0;
   out_8064224809373088056[18] = 0;
   out_8064224809373088056[19] = 0;
   out_8064224809373088056[20] = 0;
   out_8064224809373088056[21] = 0;
   out_8064224809373088056[22] = 0;
   out_8064224809373088056[23] = 0;
   out_8064224809373088056[24] = 0;
   out_8064224809373088056[25] = 1;
   out_8064224809373088056[26] = 0;
   out_8064224809373088056[27] = 0;
   out_8064224809373088056[28] = 1;
   out_8064224809373088056[29] = 0;
   out_8064224809373088056[30] = 0;
   out_8064224809373088056[31] = 0;
   out_8064224809373088056[32] = 0;
   out_8064224809373088056[33] = 0;
   out_8064224809373088056[34] = 0;
   out_8064224809373088056[35] = 0;
   out_8064224809373088056[36] = 0;
   out_8064224809373088056[37] = 0;
   out_8064224809373088056[38] = 0;
   out_8064224809373088056[39] = 0;
   out_8064224809373088056[40] = 0;
   out_8064224809373088056[41] = 0;
   out_8064224809373088056[42] = 0;
   out_8064224809373088056[43] = 0;
   out_8064224809373088056[44] = 1;
   out_8064224809373088056[45] = 0;
   out_8064224809373088056[46] = 0;
   out_8064224809373088056[47] = 1;
   out_8064224809373088056[48] = 0;
   out_8064224809373088056[49] = 0;
   out_8064224809373088056[50] = 0;
   out_8064224809373088056[51] = 0;
   out_8064224809373088056[52] = 0;
   out_8064224809373088056[53] = 0;
}
void h_10(double *state, double *unused, double *out_5046909364658623789) {
   out_5046909364658623789[0] = 9.8100000000000005*sin(state[1]) - state[4]*state[8] + state[5]*state[7] + state[12] + state[15];
   out_5046909364658623789[1] = -9.8100000000000005*sin(state[0])*cos(state[1]) + state[3]*state[8] - state[5]*state[6] + state[13] + state[16];
   out_5046909364658623789[2] = -9.8100000000000005*cos(state[0])*cos(state[1]) - state[3]*state[7] + state[4]*state[6] + state[14] + state[17];
}
void H_10(double *state, double *unused, double *out_2307354776019693225) {
   out_2307354776019693225[0] = 0;
   out_2307354776019693225[1] = 9.8100000000000005*cos(state[1]);
   out_2307354776019693225[2] = 0;
   out_2307354776019693225[3] = 0;
   out_2307354776019693225[4] = -state[8];
   out_2307354776019693225[5] = state[7];
   out_2307354776019693225[6] = 0;
   out_2307354776019693225[7] = state[5];
   out_2307354776019693225[8] = -state[4];
   out_2307354776019693225[9] = 0;
   out_2307354776019693225[10] = 0;
   out_2307354776019693225[11] = 0;
   out_2307354776019693225[12] = 1;
   out_2307354776019693225[13] = 0;
   out_2307354776019693225[14] = 0;
   out_2307354776019693225[15] = 1;
   out_2307354776019693225[16] = 0;
   out_2307354776019693225[17] = 0;
   out_2307354776019693225[18] = -9.8100000000000005*cos(state[0])*cos(state[1]);
   out_2307354776019693225[19] = 9.8100000000000005*sin(state[0])*sin(state[1]);
   out_2307354776019693225[20] = 0;
   out_2307354776019693225[21] = state[8];
   out_2307354776019693225[22] = 0;
   out_2307354776019693225[23] = -state[6];
   out_2307354776019693225[24] = -state[5];
   out_2307354776019693225[25] = 0;
   out_2307354776019693225[26] = state[3];
   out_2307354776019693225[27] = 0;
   out_2307354776019693225[28] = 0;
   out_2307354776019693225[29] = 0;
   out_2307354776019693225[30] = 0;
   out_2307354776019693225[31] = 1;
   out_2307354776019693225[32] = 0;
   out_2307354776019693225[33] = 0;
   out_2307354776019693225[34] = 1;
   out_2307354776019693225[35] = 0;
   out_2307354776019693225[36] = 9.8100000000000005*sin(state[0])*cos(state[1]);
   out_2307354776019693225[37] = 9.8100000000000005*sin(state[1])*cos(state[0]);
   out_2307354776019693225[38] = 0;
   out_2307354776019693225[39] = -state[7];
   out_2307354776019693225[40] = state[6];
   out_2307354776019693225[41] = 0;
   out_2307354776019693225[42] = state[4];
   out_2307354776019693225[43] = -state[3];
   out_2307354776019693225[44] = 0;
   out_2307354776019693225[45] = 0;
   out_2307354776019693225[46] = 0;
   out_2307354776019693225[47] = 0;
   out_2307354776019693225[48] = 0;
   out_2307354776019693225[49] = 0;
   out_2307354776019693225[50] = 1;
   out_2307354776019693225[51] = 0;
   out_2307354776019693225[52] = 0;
   out_2307354776019693225[53] = 1;
}
void h_13(double *state, double *unused, double *out_937566907379513108) {
   out_937566907379513108[0] = state[3];
   out_937566907379513108[1] = state[4];
   out_937566907379513108[2] = state[5];
}
void H_13(double *state, double *unused, double *out_7170245439004130759) {
   out_7170245439004130759[0] = 0;
   out_7170245439004130759[1] = 0;
   out_7170245439004130759[2] = 0;
   out_7170245439004130759[3] = 1;
   out_7170245439004130759[4] = 0;
   out_7170245439004130759[5] = 0;
   out_7170245439004130759[6] = 0;
   out_7170245439004130759[7] = 0;
   out_7170245439004130759[8] = 0;
   out_7170245439004130759[9] = 0;
   out_7170245439004130759[10] = 0;
   out_7170245439004130759[11] = 0;
   out_7170245439004130759[12] = 0;
   out_7170245439004130759[13] = 0;
   out_7170245439004130759[14] = 0;
   out_7170245439004130759[15] = 0;
   out_7170245439004130759[16] = 0;
   out_7170245439004130759[17] = 0;
   out_7170245439004130759[18] = 0;
   out_7170245439004130759[19] = 0;
   out_7170245439004130759[20] = 0;
   out_7170245439004130759[21] = 0;
   out_7170245439004130759[22] = 1;
   out_7170245439004130759[23] = 0;
   out_7170245439004130759[24] = 0;
   out_7170245439004130759[25] = 0;
   out_7170245439004130759[26] = 0;
   out_7170245439004130759[27] = 0;
   out_7170245439004130759[28] = 0;
   out_7170245439004130759[29] = 0;
   out_7170245439004130759[30] = 0;
   out_7170245439004130759[31] = 0;
   out_7170245439004130759[32] = 0;
   out_7170245439004130759[33] = 0;
   out_7170245439004130759[34] = 0;
   out_7170245439004130759[35] = 0;
   out_7170245439004130759[36] = 0;
   out_7170245439004130759[37] = 0;
   out_7170245439004130759[38] = 0;
   out_7170245439004130759[39] = 0;
   out_7170245439004130759[40] = 0;
   out_7170245439004130759[41] = 1;
   out_7170245439004130759[42] = 0;
   out_7170245439004130759[43] = 0;
   out_7170245439004130759[44] = 0;
   out_7170245439004130759[45] = 0;
   out_7170245439004130759[46] = 0;
   out_7170245439004130759[47] = 0;
   out_7170245439004130759[48] = 0;
   out_7170245439004130759[49] = 0;
   out_7170245439004130759[50] = 0;
   out_7170245439004130759[51] = 0;
   out_7170245439004130759[52] = 0;
   out_7170245439004130759[53] = 0;
}
void h_14(double *state, double *unused, double *out_3060378974654146380) {
   out_3060378974654146380[0] = state[6];
   out_3060378974654146380[1] = state[7];
   out_3060378974654146380[2] = state[8];
}
void H_14(double *state, double *unused, double *out_6419278407996979031) {
   out_6419278407996979031[0] = 0;
   out_6419278407996979031[1] = 0;
   out_6419278407996979031[2] = 0;
   out_6419278407996979031[3] = 0;
   out_6419278407996979031[4] = 0;
   out_6419278407996979031[5] = 0;
   out_6419278407996979031[6] = 1;
   out_6419278407996979031[7] = 0;
   out_6419278407996979031[8] = 0;
   out_6419278407996979031[9] = 0;
   out_6419278407996979031[10] = 0;
   out_6419278407996979031[11] = 0;
   out_6419278407996979031[12] = 0;
   out_6419278407996979031[13] = 0;
   out_6419278407996979031[14] = 0;
   out_6419278407996979031[15] = 0;
   out_6419278407996979031[16] = 0;
   out_6419278407996979031[17] = 0;
   out_6419278407996979031[18] = 0;
   out_6419278407996979031[19] = 0;
   out_6419278407996979031[20] = 0;
   out_6419278407996979031[21] = 0;
   out_6419278407996979031[22] = 0;
   out_6419278407996979031[23] = 0;
   out_6419278407996979031[24] = 0;
   out_6419278407996979031[25] = 1;
   out_6419278407996979031[26] = 0;
   out_6419278407996979031[27] = 0;
   out_6419278407996979031[28] = 0;
   out_6419278407996979031[29] = 0;
   out_6419278407996979031[30] = 0;
   out_6419278407996979031[31] = 0;
   out_6419278407996979031[32] = 0;
   out_6419278407996979031[33] = 0;
   out_6419278407996979031[34] = 0;
   out_6419278407996979031[35] = 0;
   out_6419278407996979031[36] = 0;
   out_6419278407996979031[37] = 0;
   out_6419278407996979031[38] = 0;
   out_6419278407996979031[39] = 0;
   out_6419278407996979031[40] = 0;
   out_6419278407996979031[41] = 0;
   out_6419278407996979031[42] = 0;
   out_6419278407996979031[43] = 0;
   out_6419278407996979031[44] = 1;
   out_6419278407996979031[45] = 0;
   out_6419278407996979031[46] = 0;
   out_6419278407996979031[47] = 0;
   out_6419278407996979031[48] = 0;
   out_6419278407996979031[49] = 0;
   out_6419278407996979031[50] = 0;
   out_6419278407996979031[51] = 0;
   out_6419278407996979031[52] = 0;
   out_6419278407996979031[53] = 0;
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
void pose_err_fun(double *nom_x, double *delta_x, double *out_7072151741544717739) {
  err_fun(nom_x, delta_x, out_7072151741544717739);
}
void pose_inv_err_fun(double *nom_x, double *true_x, double *out_7679674135364489856) {
  inv_err_fun(nom_x, true_x, out_7679674135364489856);
}
void pose_H_mod_fun(double *state, double *out_1438157598278642218) {
  H_mod_fun(state, out_1438157598278642218);
}
void pose_f_fun(double *state, double dt, double *out_2878354143045431254) {
  f_fun(state,  dt, out_2878354143045431254);
}
void pose_F_fun(double *state, double dt, double *out_9167467126176669203) {
  F_fun(state,  dt, out_9167467126176669203);
}
void pose_h_4(double *state, double *unused, double *out_2282502399296109745) {
  h_4(state, unused, out_2282502399296109745);
}
void pose_H_4(double *state, double *unused, double *out_8064224809373088056) {
  H_4(state, unused, out_8064224809373088056);
}
void pose_h_10(double *state, double *unused, double *out_5046909364658623789) {
  h_10(state, unused, out_5046909364658623789);
}
void pose_H_10(double *state, double *unused, double *out_2307354776019693225) {
  H_10(state, unused, out_2307354776019693225);
}
void pose_h_13(double *state, double *unused, double *out_937566907379513108) {
  h_13(state, unused, out_937566907379513108);
}
void pose_H_13(double *state, double *unused, double *out_7170245439004130759) {
  H_13(state, unused, out_7170245439004130759);
}
void pose_h_14(double *state, double *unused, double *out_3060378974654146380) {
  h_14(state, unused, out_3060378974654146380);
}
void pose_H_14(double *state, double *unused, double *out_6419278407996979031) {
  H_14(state, unused, out_6419278407996979031);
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

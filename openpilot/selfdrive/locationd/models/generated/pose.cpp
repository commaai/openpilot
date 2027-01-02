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
void err_fun(double *nom_x, double *delta_x, double *out_943818895446834990) {
   out_943818895446834990[0] = delta_x[0] + nom_x[0];
   out_943818895446834990[1] = delta_x[1] + nom_x[1];
   out_943818895446834990[2] = delta_x[2] + nom_x[2];
   out_943818895446834990[3] = delta_x[3] + nom_x[3];
   out_943818895446834990[4] = delta_x[4] + nom_x[4];
   out_943818895446834990[5] = delta_x[5] + nom_x[5];
   out_943818895446834990[6] = delta_x[6] + nom_x[6];
   out_943818895446834990[7] = delta_x[7] + nom_x[7];
   out_943818895446834990[8] = delta_x[8] + nom_x[8];
   out_943818895446834990[9] = delta_x[9] + nom_x[9];
   out_943818895446834990[10] = delta_x[10] + nom_x[10];
   out_943818895446834990[11] = delta_x[11] + nom_x[11];
   out_943818895446834990[12] = delta_x[12] + nom_x[12];
   out_943818895446834990[13] = delta_x[13] + nom_x[13];
   out_943818895446834990[14] = delta_x[14] + nom_x[14];
   out_943818895446834990[15] = delta_x[15] + nom_x[15];
   out_943818895446834990[16] = delta_x[16] + nom_x[16];
   out_943818895446834990[17] = delta_x[17] + nom_x[17];
}
void inv_err_fun(double *nom_x, double *true_x, double *out_588032843607569843) {
   out_588032843607569843[0] = -nom_x[0] + true_x[0];
   out_588032843607569843[1] = -nom_x[1] + true_x[1];
   out_588032843607569843[2] = -nom_x[2] + true_x[2];
   out_588032843607569843[3] = -nom_x[3] + true_x[3];
   out_588032843607569843[4] = -nom_x[4] + true_x[4];
   out_588032843607569843[5] = -nom_x[5] + true_x[5];
   out_588032843607569843[6] = -nom_x[6] + true_x[6];
   out_588032843607569843[7] = -nom_x[7] + true_x[7];
   out_588032843607569843[8] = -nom_x[8] + true_x[8];
   out_588032843607569843[9] = -nom_x[9] + true_x[9];
   out_588032843607569843[10] = -nom_x[10] + true_x[10];
   out_588032843607569843[11] = -nom_x[11] + true_x[11];
   out_588032843607569843[12] = -nom_x[12] + true_x[12];
   out_588032843607569843[13] = -nom_x[13] + true_x[13];
   out_588032843607569843[14] = -nom_x[14] + true_x[14];
   out_588032843607569843[15] = -nom_x[15] + true_x[15];
   out_588032843607569843[16] = -nom_x[16] + true_x[16];
   out_588032843607569843[17] = -nom_x[17] + true_x[17];
}
void H_mod_fun(double *state, double *out_8072727750478533771) {
   out_8072727750478533771[0] = 1.0;
   out_8072727750478533771[1] = 0.0;
   out_8072727750478533771[2] = 0.0;
   out_8072727750478533771[3] = 0.0;
   out_8072727750478533771[4] = 0.0;
   out_8072727750478533771[5] = 0.0;
   out_8072727750478533771[6] = 0.0;
   out_8072727750478533771[7] = 0.0;
   out_8072727750478533771[8] = 0.0;
   out_8072727750478533771[9] = 0.0;
   out_8072727750478533771[10] = 0.0;
   out_8072727750478533771[11] = 0.0;
   out_8072727750478533771[12] = 0.0;
   out_8072727750478533771[13] = 0.0;
   out_8072727750478533771[14] = 0.0;
   out_8072727750478533771[15] = 0.0;
   out_8072727750478533771[16] = 0.0;
   out_8072727750478533771[17] = 0.0;
   out_8072727750478533771[18] = 0.0;
   out_8072727750478533771[19] = 1.0;
   out_8072727750478533771[20] = 0.0;
   out_8072727750478533771[21] = 0.0;
   out_8072727750478533771[22] = 0.0;
   out_8072727750478533771[23] = 0.0;
   out_8072727750478533771[24] = 0.0;
   out_8072727750478533771[25] = 0.0;
   out_8072727750478533771[26] = 0.0;
   out_8072727750478533771[27] = 0.0;
   out_8072727750478533771[28] = 0.0;
   out_8072727750478533771[29] = 0.0;
   out_8072727750478533771[30] = 0.0;
   out_8072727750478533771[31] = 0.0;
   out_8072727750478533771[32] = 0.0;
   out_8072727750478533771[33] = 0.0;
   out_8072727750478533771[34] = 0.0;
   out_8072727750478533771[35] = 0.0;
   out_8072727750478533771[36] = 0.0;
   out_8072727750478533771[37] = 0.0;
   out_8072727750478533771[38] = 1.0;
   out_8072727750478533771[39] = 0.0;
   out_8072727750478533771[40] = 0.0;
   out_8072727750478533771[41] = 0.0;
   out_8072727750478533771[42] = 0.0;
   out_8072727750478533771[43] = 0.0;
   out_8072727750478533771[44] = 0.0;
   out_8072727750478533771[45] = 0.0;
   out_8072727750478533771[46] = 0.0;
   out_8072727750478533771[47] = 0.0;
   out_8072727750478533771[48] = 0.0;
   out_8072727750478533771[49] = 0.0;
   out_8072727750478533771[50] = 0.0;
   out_8072727750478533771[51] = 0.0;
   out_8072727750478533771[52] = 0.0;
   out_8072727750478533771[53] = 0.0;
   out_8072727750478533771[54] = 0.0;
   out_8072727750478533771[55] = 0.0;
   out_8072727750478533771[56] = 0.0;
   out_8072727750478533771[57] = 1.0;
   out_8072727750478533771[58] = 0.0;
   out_8072727750478533771[59] = 0.0;
   out_8072727750478533771[60] = 0.0;
   out_8072727750478533771[61] = 0.0;
   out_8072727750478533771[62] = 0.0;
   out_8072727750478533771[63] = 0.0;
   out_8072727750478533771[64] = 0.0;
   out_8072727750478533771[65] = 0.0;
   out_8072727750478533771[66] = 0.0;
   out_8072727750478533771[67] = 0.0;
   out_8072727750478533771[68] = 0.0;
   out_8072727750478533771[69] = 0.0;
   out_8072727750478533771[70] = 0.0;
   out_8072727750478533771[71] = 0.0;
   out_8072727750478533771[72] = 0.0;
   out_8072727750478533771[73] = 0.0;
   out_8072727750478533771[74] = 0.0;
   out_8072727750478533771[75] = 0.0;
   out_8072727750478533771[76] = 1.0;
   out_8072727750478533771[77] = 0.0;
   out_8072727750478533771[78] = 0.0;
   out_8072727750478533771[79] = 0.0;
   out_8072727750478533771[80] = 0.0;
   out_8072727750478533771[81] = 0.0;
   out_8072727750478533771[82] = 0.0;
   out_8072727750478533771[83] = 0.0;
   out_8072727750478533771[84] = 0.0;
   out_8072727750478533771[85] = 0.0;
   out_8072727750478533771[86] = 0.0;
   out_8072727750478533771[87] = 0.0;
   out_8072727750478533771[88] = 0.0;
   out_8072727750478533771[89] = 0.0;
   out_8072727750478533771[90] = 0.0;
   out_8072727750478533771[91] = 0.0;
   out_8072727750478533771[92] = 0.0;
   out_8072727750478533771[93] = 0.0;
   out_8072727750478533771[94] = 0.0;
   out_8072727750478533771[95] = 1.0;
   out_8072727750478533771[96] = 0.0;
   out_8072727750478533771[97] = 0.0;
   out_8072727750478533771[98] = 0.0;
   out_8072727750478533771[99] = 0.0;
   out_8072727750478533771[100] = 0.0;
   out_8072727750478533771[101] = 0.0;
   out_8072727750478533771[102] = 0.0;
   out_8072727750478533771[103] = 0.0;
   out_8072727750478533771[104] = 0.0;
   out_8072727750478533771[105] = 0.0;
   out_8072727750478533771[106] = 0.0;
   out_8072727750478533771[107] = 0.0;
   out_8072727750478533771[108] = 0.0;
   out_8072727750478533771[109] = 0.0;
   out_8072727750478533771[110] = 0.0;
   out_8072727750478533771[111] = 0.0;
   out_8072727750478533771[112] = 0.0;
   out_8072727750478533771[113] = 0.0;
   out_8072727750478533771[114] = 1.0;
   out_8072727750478533771[115] = 0.0;
   out_8072727750478533771[116] = 0.0;
   out_8072727750478533771[117] = 0.0;
   out_8072727750478533771[118] = 0.0;
   out_8072727750478533771[119] = 0.0;
   out_8072727750478533771[120] = 0.0;
   out_8072727750478533771[121] = 0.0;
   out_8072727750478533771[122] = 0.0;
   out_8072727750478533771[123] = 0.0;
   out_8072727750478533771[124] = 0.0;
   out_8072727750478533771[125] = 0.0;
   out_8072727750478533771[126] = 0.0;
   out_8072727750478533771[127] = 0.0;
   out_8072727750478533771[128] = 0.0;
   out_8072727750478533771[129] = 0.0;
   out_8072727750478533771[130] = 0.0;
   out_8072727750478533771[131] = 0.0;
   out_8072727750478533771[132] = 0.0;
   out_8072727750478533771[133] = 1.0;
   out_8072727750478533771[134] = 0.0;
   out_8072727750478533771[135] = 0.0;
   out_8072727750478533771[136] = 0.0;
   out_8072727750478533771[137] = 0.0;
   out_8072727750478533771[138] = 0.0;
   out_8072727750478533771[139] = 0.0;
   out_8072727750478533771[140] = 0.0;
   out_8072727750478533771[141] = 0.0;
   out_8072727750478533771[142] = 0.0;
   out_8072727750478533771[143] = 0.0;
   out_8072727750478533771[144] = 0.0;
   out_8072727750478533771[145] = 0.0;
   out_8072727750478533771[146] = 0.0;
   out_8072727750478533771[147] = 0.0;
   out_8072727750478533771[148] = 0.0;
   out_8072727750478533771[149] = 0.0;
   out_8072727750478533771[150] = 0.0;
   out_8072727750478533771[151] = 0.0;
   out_8072727750478533771[152] = 1.0;
   out_8072727750478533771[153] = 0.0;
   out_8072727750478533771[154] = 0.0;
   out_8072727750478533771[155] = 0.0;
   out_8072727750478533771[156] = 0.0;
   out_8072727750478533771[157] = 0.0;
   out_8072727750478533771[158] = 0.0;
   out_8072727750478533771[159] = 0.0;
   out_8072727750478533771[160] = 0.0;
   out_8072727750478533771[161] = 0.0;
   out_8072727750478533771[162] = 0.0;
   out_8072727750478533771[163] = 0.0;
   out_8072727750478533771[164] = 0.0;
   out_8072727750478533771[165] = 0.0;
   out_8072727750478533771[166] = 0.0;
   out_8072727750478533771[167] = 0.0;
   out_8072727750478533771[168] = 0.0;
   out_8072727750478533771[169] = 0.0;
   out_8072727750478533771[170] = 0.0;
   out_8072727750478533771[171] = 1.0;
   out_8072727750478533771[172] = 0.0;
   out_8072727750478533771[173] = 0.0;
   out_8072727750478533771[174] = 0.0;
   out_8072727750478533771[175] = 0.0;
   out_8072727750478533771[176] = 0.0;
   out_8072727750478533771[177] = 0.0;
   out_8072727750478533771[178] = 0.0;
   out_8072727750478533771[179] = 0.0;
   out_8072727750478533771[180] = 0.0;
   out_8072727750478533771[181] = 0.0;
   out_8072727750478533771[182] = 0.0;
   out_8072727750478533771[183] = 0.0;
   out_8072727750478533771[184] = 0.0;
   out_8072727750478533771[185] = 0.0;
   out_8072727750478533771[186] = 0.0;
   out_8072727750478533771[187] = 0.0;
   out_8072727750478533771[188] = 0.0;
   out_8072727750478533771[189] = 0.0;
   out_8072727750478533771[190] = 1.0;
   out_8072727750478533771[191] = 0.0;
   out_8072727750478533771[192] = 0.0;
   out_8072727750478533771[193] = 0.0;
   out_8072727750478533771[194] = 0.0;
   out_8072727750478533771[195] = 0.0;
   out_8072727750478533771[196] = 0.0;
   out_8072727750478533771[197] = 0.0;
   out_8072727750478533771[198] = 0.0;
   out_8072727750478533771[199] = 0.0;
   out_8072727750478533771[200] = 0.0;
   out_8072727750478533771[201] = 0.0;
   out_8072727750478533771[202] = 0.0;
   out_8072727750478533771[203] = 0.0;
   out_8072727750478533771[204] = 0.0;
   out_8072727750478533771[205] = 0.0;
   out_8072727750478533771[206] = 0.0;
   out_8072727750478533771[207] = 0.0;
   out_8072727750478533771[208] = 0.0;
   out_8072727750478533771[209] = 1.0;
   out_8072727750478533771[210] = 0.0;
   out_8072727750478533771[211] = 0.0;
   out_8072727750478533771[212] = 0.0;
   out_8072727750478533771[213] = 0.0;
   out_8072727750478533771[214] = 0.0;
   out_8072727750478533771[215] = 0.0;
   out_8072727750478533771[216] = 0.0;
   out_8072727750478533771[217] = 0.0;
   out_8072727750478533771[218] = 0.0;
   out_8072727750478533771[219] = 0.0;
   out_8072727750478533771[220] = 0.0;
   out_8072727750478533771[221] = 0.0;
   out_8072727750478533771[222] = 0.0;
   out_8072727750478533771[223] = 0.0;
   out_8072727750478533771[224] = 0.0;
   out_8072727750478533771[225] = 0.0;
   out_8072727750478533771[226] = 0.0;
   out_8072727750478533771[227] = 0.0;
   out_8072727750478533771[228] = 1.0;
   out_8072727750478533771[229] = 0.0;
   out_8072727750478533771[230] = 0.0;
   out_8072727750478533771[231] = 0.0;
   out_8072727750478533771[232] = 0.0;
   out_8072727750478533771[233] = 0.0;
   out_8072727750478533771[234] = 0.0;
   out_8072727750478533771[235] = 0.0;
   out_8072727750478533771[236] = 0.0;
   out_8072727750478533771[237] = 0.0;
   out_8072727750478533771[238] = 0.0;
   out_8072727750478533771[239] = 0.0;
   out_8072727750478533771[240] = 0.0;
   out_8072727750478533771[241] = 0.0;
   out_8072727750478533771[242] = 0.0;
   out_8072727750478533771[243] = 0.0;
   out_8072727750478533771[244] = 0.0;
   out_8072727750478533771[245] = 0.0;
   out_8072727750478533771[246] = 0.0;
   out_8072727750478533771[247] = 1.0;
   out_8072727750478533771[248] = 0.0;
   out_8072727750478533771[249] = 0.0;
   out_8072727750478533771[250] = 0.0;
   out_8072727750478533771[251] = 0.0;
   out_8072727750478533771[252] = 0.0;
   out_8072727750478533771[253] = 0.0;
   out_8072727750478533771[254] = 0.0;
   out_8072727750478533771[255] = 0.0;
   out_8072727750478533771[256] = 0.0;
   out_8072727750478533771[257] = 0.0;
   out_8072727750478533771[258] = 0.0;
   out_8072727750478533771[259] = 0.0;
   out_8072727750478533771[260] = 0.0;
   out_8072727750478533771[261] = 0.0;
   out_8072727750478533771[262] = 0.0;
   out_8072727750478533771[263] = 0.0;
   out_8072727750478533771[264] = 0.0;
   out_8072727750478533771[265] = 0.0;
   out_8072727750478533771[266] = 1.0;
   out_8072727750478533771[267] = 0.0;
   out_8072727750478533771[268] = 0.0;
   out_8072727750478533771[269] = 0.0;
   out_8072727750478533771[270] = 0.0;
   out_8072727750478533771[271] = 0.0;
   out_8072727750478533771[272] = 0.0;
   out_8072727750478533771[273] = 0.0;
   out_8072727750478533771[274] = 0.0;
   out_8072727750478533771[275] = 0.0;
   out_8072727750478533771[276] = 0.0;
   out_8072727750478533771[277] = 0.0;
   out_8072727750478533771[278] = 0.0;
   out_8072727750478533771[279] = 0.0;
   out_8072727750478533771[280] = 0.0;
   out_8072727750478533771[281] = 0.0;
   out_8072727750478533771[282] = 0.0;
   out_8072727750478533771[283] = 0.0;
   out_8072727750478533771[284] = 0.0;
   out_8072727750478533771[285] = 1.0;
   out_8072727750478533771[286] = 0.0;
   out_8072727750478533771[287] = 0.0;
   out_8072727750478533771[288] = 0.0;
   out_8072727750478533771[289] = 0.0;
   out_8072727750478533771[290] = 0.0;
   out_8072727750478533771[291] = 0.0;
   out_8072727750478533771[292] = 0.0;
   out_8072727750478533771[293] = 0.0;
   out_8072727750478533771[294] = 0.0;
   out_8072727750478533771[295] = 0.0;
   out_8072727750478533771[296] = 0.0;
   out_8072727750478533771[297] = 0.0;
   out_8072727750478533771[298] = 0.0;
   out_8072727750478533771[299] = 0.0;
   out_8072727750478533771[300] = 0.0;
   out_8072727750478533771[301] = 0.0;
   out_8072727750478533771[302] = 0.0;
   out_8072727750478533771[303] = 0.0;
   out_8072727750478533771[304] = 1.0;
   out_8072727750478533771[305] = 0.0;
   out_8072727750478533771[306] = 0.0;
   out_8072727750478533771[307] = 0.0;
   out_8072727750478533771[308] = 0.0;
   out_8072727750478533771[309] = 0.0;
   out_8072727750478533771[310] = 0.0;
   out_8072727750478533771[311] = 0.0;
   out_8072727750478533771[312] = 0.0;
   out_8072727750478533771[313] = 0.0;
   out_8072727750478533771[314] = 0.0;
   out_8072727750478533771[315] = 0.0;
   out_8072727750478533771[316] = 0.0;
   out_8072727750478533771[317] = 0.0;
   out_8072727750478533771[318] = 0.0;
   out_8072727750478533771[319] = 0.0;
   out_8072727750478533771[320] = 0.0;
   out_8072727750478533771[321] = 0.0;
   out_8072727750478533771[322] = 0.0;
   out_8072727750478533771[323] = 1.0;
}
void f_fun(double *state, double dt, double *out_5768713683465338587) {
   out_5768713683465338587[0] = atan2((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), -(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]));
   out_5768713683465338587[1] = asin(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]));
   out_5768713683465338587[2] = atan2(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), -(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]));
   out_5768713683465338587[3] = dt*state[12] + state[3];
   out_5768713683465338587[4] = dt*state[13] + state[4];
   out_5768713683465338587[5] = dt*state[14] + state[5];
   out_5768713683465338587[6] = state[6];
   out_5768713683465338587[7] = state[7];
   out_5768713683465338587[8] = state[8];
   out_5768713683465338587[9] = state[9];
   out_5768713683465338587[10] = state[10];
   out_5768713683465338587[11] = state[11];
   out_5768713683465338587[12] = state[12];
   out_5768713683465338587[13] = state[13];
   out_5768713683465338587[14] = state[14];
   out_5768713683465338587[15] = state[15];
   out_5768713683465338587[16] = state[16];
   out_5768713683465338587[17] = state[17];
}
void F_fun(double *state, double dt, double *out_5615440754110996009) {
   out_5615440754110996009[0] = ((-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*cos(state[0])*cos(state[1]) - sin(state[0])*cos(dt*state[6])*cos(dt*state[7])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + ((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*cos(state[0])*cos(state[1]) - sin(dt*state[6])*sin(state[0])*cos(dt*state[7])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_5615440754110996009[1] = ((-sin(dt*state[6])*sin(dt*state[8]) - sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*cos(state[1]) - (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*sin(state[1]) - sin(state[1])*cos(dt*state[6])*cos(dt*state[7])*cos(state[0]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*sin(state[1]) + (-sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) + sin(dt*state[8])*cos(dt*state[6]))*cos(state[1]) - sin(dt*state[6])*sin(state[1])*cos(dt*state[7])*cos(state[0]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_5615440754110996009[2] = 0;
   out_5615440754110996009[3] = 0;
   out_5615440754110996009[4] = 0;
   out_5615440754110996009[5] = 0;
   out_5615440754110996009[6] = (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(dt*cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*sin(dt*state[8]) - dt*sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-dt*sin(dt*state[6])*cos(dt*state[8]) + dt*sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) - dt*cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (dt*sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_5615440754110996009[7] = (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[6])*sin(dt*state[7])*cos(state[0])*cos(state[1]) + dt*sin(dt*state[6])*sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) - dt*sin(dt*state[6])*sin(state[1])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[7])*cos(dt*state[6])*cos(state[0])*cos(state[1]) + dt*sin(dt*state[8])*sin(state[0])*cos(dt*state[6])*cos(dt*state[7])*cos(state[1]) - dt*sin(state[1])*cos(dt*state[6])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_5615440754110996009[8] = ((dt*sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + dt*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (dt*sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + ((dt*sin(dt*state[6])*sin(dt*state[8]) + dt*sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*cos(dt*state[8]) + dt*sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_5615440754110996009[9] = 0;
   out_5615440754110996009[10] = 0;
   out_5615440754110996009[11] = 0;
   out_5615440754110996009[12] = 0;
   out_5615440754110996009[13] = 0;
   out_5615440754110996009[14] = 0;
   out_5615440754110996009[15] = 0;
   out_5615440754110996009[16] = 0;
   out_5615440754110996009[17] = 0;
   out_5615440754110996009[18] = (-sin(dt*state[7])*sin(state[0])*cos(state[1]) - sin(dt*state[8])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_5615440754110996009[19] = (-sin(dt*state[7])*sin(state[1])*cos(state[0]) + sin(dt*state[8])*sin(state[0])*sin(state[1])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_5615440754110996009[20] = 0;
   out_5615440754110996009[21] = 0;
   out_5615440754110996009[22] = 0;
   out_5615440754110996009[23] = 0;
   out_5615440754110996009[24] = 0;
   out_5615440754110996009[25] = (dt*sin(dt*state[7])*sin(dt*state[8])*sin(state[0])*cos(state[1]) - dt*sin(dt*state[7])*sin(state[1])*cos(dt*state[8]) + dt*cos(dt*state[7])*cos(state[0])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_5615440754110996009[26] = (-dt*sin(dt*state[8])*sin(state[1])*cos(dt*state[7]) - dt*sin(state[0])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_5615440754110996009[27] = 0;
   out_5615440754110996009[28] = 0;
   out_5615440754110996009[29] = 0;
   out_5615440754110996009[30] = 0;
   out_5615440754110996009[31] = 0;
   out_5615440754110996009[32] = 0;
   out_5615440754110996009[33] = 0;
   out_5615440754110996009[34] = 0;
   out_5615440754110996009[35] = 0;
   out_5615440754110996009[36] = ((sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[7]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[7]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_5615440754110996009[37] = (-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(-sin(dt*state[7])*sin(state[2])*cos(state[0])*cos(state[1]) + sin(dt*state[8])*sin(state[0])*sin(state[2])*cos(dt*state[7])*cos(state[1]) - sin(state[1])*sin(state[2])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*(-sin(dt*state[7])*cos(state[0])*cos(state[1])*cos(state[2]) + sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1])*cos(state[2]) - sin(state[1])*cos(dt*state[7])*cos(dt*state[8])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_5615440754110996009[38] = ((-sin(state[0])*sin(state[2]) - sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (-sin(state[0])*sin(state[1])*sin(state[2]) - cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_5615440754110996009[39] = 0;
   out_5615440754110996009[40] = 0;
   out_5615440754110996009[41] = 0;
   out_5615440754110996009[42] = 0;
   out_5615440754110996009[43] = (-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(dt*(sin(state[0])*cos(state[2]) - sin(state[1])*sin(state[2])*cos(state[0]))*cos(dt*state[7]) - dt*(sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[7])*sin(dt*state[8]) - dt*sin(dt*state[7])*sin(state[2])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*(dt*(-sin(state[0])*sin(state[2]) - sin(state[1])*cos(state[0])*cos(state[2]))*cos(dt*state[7]) - dt*(sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[7])*sin(dt*state[8]) - dt*sin(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_5615440754110996009[44] = (dt*(sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*cos(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*sin(state[2])*cos(dt*state[7])*cos(state[1]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + (dt*(sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*cos(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[7])*cos(state[1])*cos(state[2]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_5615440754110996009[45] = 0;
   out_5615440754110996009[46] = 0;
   out_5615440754110996009[47] = 0;
   out_5615440754110996009[48] = 0;
   out_5615440754110996009[49] = 0;
   out_5615440754110996009[50] = 0;
   out_5615440754110996009[51] = 0;
   out_5615440754110996009[52] = 0;
   out_5615440754110996009[53] = 0;
   out_5615440754110996009[54] = 0;
   out_5615440754110996009[55] = 0;
   out_5615440754110996009[56] = 0;
   out_5615440754110996009[57] = 1;
   out_5615440754110996009[58] = 0;
   out_5615440754110996009[59] = 0;
   out_5615440754110996009[60] = 0;
   out_5615440754110996009[61] = 0;
   out_5615440754110996009[62] = 0;
   out_5615440754110996009[63] = 0;
   out_5615440754110996009[64] = 0;
   out_5615440754110996009[65] = 0;
   out_5615440754110996009[66] = dt;
   out_5615440754110996009[67] = 0;
   out_5615440754110996009[68] = 0;
   out_5615440754110996009[69] = 0;
   out_5615440754110996009[70] = 0;
   out_5615440754110996009[71] = 0;
   out_5615440754110996009[72] = 0;
   out_5615440754110996009[73] = 0;
   out_5615440754110996009[74] = 0;
   out_5615440754110996009[75] = 0;
   out_5615440754110996009[76] = 1;
   out_5615440754110996009[77] = 0;
   out_5615440754110996009[78] = 0;
   out_5615440754110996009[79] = 0;
   out_5615440754110996009[80] = 0;
   out_5615440754110996009[81] = 0;
   out_5615440754110996009[82] = 0;
   out_5615440754110996009[83] = 0;
   out_5615440754110996009[84] = 0;
   out_5615440754110996009[85] = dt;
   out_5615440754110996009[86] = 0;
   out_5615440754110996009[87] = 0;
   out_5615440754110996009[88] = 0;
   out_5615440754110996009[89] = 0;
   out_5615440754110996009[90] = 0;
   out_5615440754110996009[91] = 0;
   out_5615440754110996009[92] = 0;
   out_5615440754110996009[93] = 0;
   out_5615440754110996009[94] = 0;
   out_5615440754110996009[95] = 1;
   out_5615440754110996009[96] = 0;
   out_5615440754110996009[97] = 0;
   out_5615440754110996009[98] = 0;
   out_5615440754110996009[99] = 0;
   out_5615440754110996009[100] = 0;
   out_5615440754110996009[101] = 0;
   out_5615440754110996009[102] = 0;
   out_5615440754110996009[103] = 0;
   out_5615440754110996009[104] = dt;
   out_5615440754110996009[105] = 0;
   out_5615440754110996009[106] = 0;
   out_5615440754110996009[107] = 0;
   out_5615440754110996009[108] = 0;
   out_5615440754110996009[109] = 0;
   out_5615440754110996009[110] = 0;
   out_5615440754110996009[111] = 0;
   out_5615440754110996009[112] = 0;
   out_5615440754110996009[113] = 0;
   out_5615440754110996009[114] = 1;
   out_5615440754110996009[115] = 0;
   out_5615440754110996009[116] = 0;
   out_5615440754110996009[117] = 0;
   out_5615440754110996009[118] = 0;
   out_5615440754110996009[119] = 0;
   out_5615440754110996009[120] = 0;
   out_5615440754110996009[121] = 0;
   out_5615440754110996009[122] = 0;
   out_5615440754110996009[123] = 0;
   out_5615440754110996009[124] = 0;
   out_5615440754110996009[125] = 0;
   out_5615440754110996009[126] = 0;
   out_5615440754110996009[127] = 0;
   out_5615440754110996009[128] = 0;
   out_5615440754110996009[129] = 0;
   out_5615440754110996009[130] = 0;
   out_5615440754110996009[131] = 0;
   out_5615440754110996009[132] = 0;
   out_5615440754110996009[133] = 1;
   out_5615440754110996009[134] = 0;
   out_5615440754110996009[135] = 0;
   out_5615440754110996009[136] = 0;
   out_5615440754110996009[137] = 0;
   out_5615440754110996009[138] = 0;
   out_5615440754110996009[139] = 0;
   out_5615440754110996009[140] = 0;
   out_5615440754110996009[141] = 0;
   out_5615440754110996009[142] = 0;
   out_5615440754110996009[143] = 0;
   out_5615440754110996009[144] = 0;
   out_5615440754110996009[145] = 0;
   out_5615440754110996009[146] = 0;
   out_5615440754110996009[147] = 0;
   out_5615440754110996009[148] = 0;
   out_5615440754110996009[149] = 0;
   out_5615440754110996009[150] = 0;
   out_5615440754110996009[151] = 0;
   out_5615440754110996009[152] = 1;
   out_5615440754110996009[153] = 0;
   out_5615440754110996009[154] = 0;
   out_5615440754110996009[155] = 0;
   out_5615440754110996009[156] = 0;
   out_5615440754110996009[157] = 0;
   out_5615440754110996009[158] = 0;
   out_5615440754110996009[159] = 0;
   out_5615440754110996009[160] = 0;
   out_5615440754110996009[161] = 0;
   out_5615440754110996009[162] = 0;
   out_5615440754110996009[163] = 0;
   out_5615440754110996009[164] = 0;
   out_5615440754110996009[165] = 0;
   out_5615440754110996009[166] = 0;
   out_5615440754110996009[167] = 0;
   out_5615440754110996009[168] = 0;
   out_5615440754110996009[169] = 0;
   out_5615440754110996009[170] = 0;
   out_5615440754110996009[171] = 1;
   out_5615440754110996009[172] = 0;
   out_5615440754110996009[173] = 0;
   out_5615440754110996009[174] = 0;
   out_5615440754110996009[175] = 0;
   out_5615440754110996009[176] = 0;
   out_5615440754110996009[177] = 0;
   out_5615440754110996009[178] = 0;
   out_5615440754110996009[179] = 0;
   out_5615440754110996009[180] = 0;
   out_5615440754110996009[181] = 0;
   out_5615440754110996009[182] = 0;
   out_5615440754110996009[183] = 0;
   out_5615440754110996009[184] = 0;
   out_5615440754110996009[185] = 0;
   out_5615440754110996009[186] = 0;
   out_5615440754110996009[187] = 0;
   out_5615440754110996009[188] = 0;
   out_5615440754110996009[189] = 0;
   out_5615440754110996009[190] = 1;
   out_5615440754110996009[191] = 0;
   out_5615440754110996009[192] = 0;
   out_5615440754110996009[193] = 0;
   out_5615440754110996009[194] = 0;
   out_5615440754110996009[195] = 0;
   out_5615440754110996009[196] = 0;
   out_5615440754110996009[197] = 0;
   out_5615440754110996009[198] = 0;
   out_5615440754110996009[199] = 0;
   out_5615440754110996009[200] = 0;
   out_5615440754110996009[201] = 0;
   out_5615440754110996009[202] = 0;
   out_5615440754110996009[203] = 0;
   out_5615440754110996009[204] = 0;
   out_5615440754110996009[205] = 0;
   out_5615440754110996009[206] = 0;
   out_5615440754110996009[207] = 0;
   out_5615440754110996009[208] = 0;
   out_5615440754110996009[209] = 1;
   out_5615440754110996009[210] = 0;
   out_5615440754110996009[211] = 0;
   out_5615440754110996009[212] = 0;
   out_5615440754110996009[213] = 0;
   out_5615440754110996009[214] = 0;
   out_5615440754110996009[215] = 0;
   out_5615440754110996009[216] = 0;
   out_5615440754110996009[217] = 0;
   out_5615440754110996009[218] = 0;
   out_5615440754110996009[219] = 0;
   out_5615440754110996009[220] = 0;
   out_5615440754110996009[221] = 0;
   out_5615440754110996009[222] = 0;
   out_5615440754110996009[223] = 0;
   out_5615440754110996009[224] = 0;
   out_5615440754110996009[225] = 0;
   out_5615440754110996009[226] = 0;
   out_5615440754110996009[227] = 0;
   out_5615440754110996009[228] = 1;
   out_5615440754110996009[229] = 0;
   out_5615440754110996009[230] = 0;
   out_5615440754110996009[231] = 0;
   out_5615440754110996009[232] = 0;
   out_5615440754110996009[233] = 0;
   out_5615440754110996009[234] = 0;
   out_5615440754110996009[235] = 0;
   out_5615440754110996009[236] = 0;
   out_5615440754110996009[237] = 0;
   out_5615440754110996009[238] = 0;
   out_5615440754110996009[239] = 0;
   out_5615440754110996009[240] = 0;
   out_5615440754110996009[241] = 0;
   out_5615440754110996009[242] = 0;
   out_5615440754110996009[243] = 0;
   out_5615440754110996009[244] = 0;
   out_5615440754110996009[245] = 0;
   out_5615440754110996009[246] = 0;
   out_5615440754110996009[247] = 1;
   out_5615440754110996009[248] = 0;
   out_5615440754110996009[249] = 0;
   out_5615440754110996009[250] = 0;
   out_5615440754110996009[251] = 0;
   out_5615440754110996009[252] = 0;
   out_5615440754110996009[253] = 0;
   out_5615440754110996009[254] = 0;
   out_5615440754110996009[255] = 0;
   out_5615440754110996009[256] = 0;
   out_5615440754110996009[257] = 0;
   out_5615440754110996009[258] = 0;
   out_5615440754110996009[259] = 0;
   out_5615440754110996009[260] = 0;
   out_5615440754110996009[261] = 0;
   out_5615440754110996009[262] = 0;
   out_5615440754110996009[263] = 0;
   out_5615440754110996009[264] = 0;
   out_5615440754110996009[265] = 0;
   out_5615440754110996009[266] = 1;
   out_5615440754110996009[267] = 0;
   out_5615440754110996009[268] = 0;
   out_5615440754110996009[269] = 0;
   out_5615440754110996009[270] = 0;
   out_5615440754110996009[271] = 0;
   out_5615440754110996009[272] = 0;
   out_5615440754110996009[273] = 0;
   out_5615440754110996009[274] = 0;
   out_5615440754110996009[275] = 0;
   out_5615440754110996009[276] = 0;
   out_5615440754110996009[277] = 0;
   out_5615440754110996009[278] = 0;
   out_5615440754110996009[279] = 0;
   out_5615440754110996009[280] = 0;
   out_5615440754110996009[281] = 0;
   out_5615440754110996009[282] = 0;
   out_5615440754110996009[283] = 0;
   out_5615440754110996009[284] = 0;
   out_5615440754110996009[285] = 1;
   out_5615440754110996009[286] = 0;
   out_5615440754110996009[287] = 0;
   out_5615440754110996009[288] = 0;
   out_5615440754110996009[289] = 0;
   out_5615440754110996009[290] = 0;
   out_5615440754110996009[291] = 0;
   out_5615440754110996009[292] = 0;
   out_5615440754110996009[293] = 0;
   out_5615440754110996009[294] = 0;
   out_5615440754110996009[295] = 0;
   out_5615440754110996009[296] = 0;
   out_5615440754110996009[297] = 0;
   out_5615440754110996009[298] = 0;
   out_5615440754110996009[299] = 0;
   out_5615440754110996009[300] = 0;
   out_5615440754110996009[301] = 0;
   out_5615440754110996009[302] = 0;
   out_5615440754110996009[303] = 0;
   out_5615440754110996009[304] = 1;
   out_5615440754110996009[305] = 0;
   out_5615440754110996009[306] = 0;
   out_5615440754110996009[307] = 0;
   out_5615440754110996009[308] = 0;
   out_5615440754110996009[309] = 0;
   out_5615440754110996009[310] = 0;
   out_5615440754110996009[311] = 0;
   out_5615440754110996009[312] = 0;
   out_5615440754110996009[313] = 0;
   out_5615440754110996009[314] = 0;
   out_5615440754110996009[315] = 0;
   out_5615440754110996009[316] = 0;
   out_5615440754110996009[317] = 0;
   out_5615440754110996009[318] = 0;
   out_5615440754110996009[319] = 0;
   out_5615440754110996009[320] = 0;
   out_5615440754110996009[321] = 0;
   out_5615440754110996009[322] = 0;
   out_5615440754110996009[323] = 1;
}
void h_4(double *state, double *unused, double *out_6325643168558632571) {
   out_6325643168558632571[0] = state[6] + state[9];
   out_6325643168558632571[1] = state[7] + state[10];
   out_6325643168558632571[2] = state[8] + state[11];
}
void H_4(double *state, double *unused, double *out_6253029024572236910) {
   out_6253029024572236910[0] = 0;
   out_6253029024572236910[1] = 0;
   out_6253029024572236910[2] = 0;
   out_6253029024572236910[3] = 0;
   out_6253029024572236910[4] = 0;
   out_6253029024572236910[5] = 0;
   out_6253029024572236910[6] = 1;
   out_6253029024572236910[7] = 0;
   out_6253029024572236910[8] = 0;
   out_6253029024572236910[9] = 1;
   out_6253029024572236910[10] = 0;
   out_6253029024572236910[11] = 0;
   out_6253029024572236910[12] = 0;
   out_6253029024572236910[13] = 0;
   out_6253029024572236910[14] = 0;
   out_6253029024572236910[15] = 0;
   out_6253029024572236910[16] = 0;
   out_6253029024572236910[17] = 0;
   out_6253029024572236910[18] = 0;
   out_6253029024572236910[19] = 0;
   out_6253029024572236910[20] = 0;
   out_6253029024572236910[21] = 0;
   out_6253029024572236910[22] = 0;
   out_6253029024572236910[23] = 0;
   out_6253029024572236910[24] = 0;
   out_6253029024572236910[25] = 1;
   out_6253029024572236910[26] = 0;
   out_6253029024572236910[27] = 0;
   out_6253029024572236910[28] = 1;
   out_6253029024572236910[29] = 0;
   out_6253029024572236910[30] = 0;
   out_6253029024572236910[31] = 0;
   out_6253029024572236910[32] = 0;
   out_6253029024572236910[33] = 0;
   out_6253029024572236910[34] = 0;
   out_6253029024572236910[35] = 0;
   out_6253029024572236910[36] = 0;
   out_6253029024572236910[37] = 0;
   out_6253029024572236910[38] = 0;
   out_6253029024572236910[39] = 0;
   out_6253029024572236910[40] = 0;
   out_6253029024572236910[41] = 0;
   out_6253029024572236910[42] = 0;
   out_6253029024572236910[43] = 0;
   out_6253029024572236910[44] = 1;
   out_6253029024572236910[45] = 0;
   out_6253029024572236910[46] = 0;
   out_6253029024572236910[47] = 1;
   out_6253029024572236910[48] = 0;
   out_6253029024572236910[49] = 0;
   out_6253029024572236910[50] = 0;
   out_6253029024572236910[51] = 0;
   out_6253029024572236910[52] = 0;
   out_6253029024572236910[53] = 0;
}
void h_10(double *state, double *unused, double *out_2494180351787763756) {
   out_2494180351787763756[0] = 9.8100000000000005*sin(state[1]) - state[4]*state[8] + state[5]*state[7] + state[12] + state[15];
   out_2494180351787763756[1] = -9.8100000000000005*sin(state[0])*cos(state[1]) + state[3]*state[8] - state[5]*state[6] + state[13] + state[16];
   out_2494180351787763756[2] = -9.8100000000000005*cos(state[0])*cos(state[1]) - state[3]*state[7] + state[4]*state[6] + state[14] + state[17];
}
void H_10(double *state, double *unused, double *out_4284659763483957586) {
   out_4284659763483957586[0] = 0;
   out_4284659763483957586[1] = 9.8100000000000005*cos(state[1]);
   out_4284659763483957586[2] = 0;
   out_4284659763483957586[3] = 0;
   out_4284659763483957586[4] = -state[8];
   out_4284659763483957586[5] = state[7];
   out_4284659763483957586[6] = 0;
   out_4284659763483957586[7] = state[5];
   out_4284659763483957586[8] = -state[4];
   out_4284659763483957586[9] = 0;
   out_4284659763483957586[10] = 0;
   out_4284659763483957586[11] = 0;
   out_4284659763483957586[12] = 1;
   out_4284659763483957586[13] = 0;
   out_4284659763483957586[14] = 0;
   out_4284659763483957586[15] = 1;
   out_4284659763483957586[16] = 0;
   out_4284659763483957586[17] = 0;
   out_4284659763483957586[18] = -9.8100000000000005*cos(state[0])*cos(state[1]);
   out_4284659763483957586[19] = 9.8100000000000005*sin(state[0])*sin(state[1]);
   out_4284659763483957586[20] = 0;
   out_4284659763483957586[21] = state[8];
   out_4284659763483957586[22] = 0;
   out_4284659763483957586[23] = -state[6];
   out_4284659763483957586[24] = -state[5];
   out_4284659763483957586[25] = 0;
   out_4284659763483957586[26] = state[3];
   out_4284659763483957586[27] = 0;
   out_4284659763483957586[28] = 0;
   out_4284659763483957586[29] = 0;
   out_4284659763483957586[30] = 0;
   out_4284659763483957586[31] = 1;
   out_4284659763483957586[32] = 0;
   out_4284659763483957586[33] = 0;
   out_4284659763483957586[34] = 1;
   out_4284659763483957586[35] = 0;
   out_4284659763483957586[36] = 9.8100000000000005*sin(state[0])*cos(state[1]);
   out_4284659763483957586[37] = 9.8100000000000005*sin(state[1])*cos(state[0]);
   out_4284659763483957586[38] = 0;
   out_4284659763483957586[39] = -state[7];
   out_4284659763483957586[40] = state[6];
   out_4284659763483957586[41] = 0;
   out_4284659763483957586[42] = state[4];
   out_4284659763483957586[43] = -state[3];
   out_4284659763483957586[44] = 0;
   out_4284659763483957586[45] = 0;
   out_4284659763483957586[46] = 0;
   out_4284659763483957586[47] = 0;
   out_4284659763483957586[48] = 0;
   out_4284659763483957586[49] = 0;
   out_4284659763483957586[50] = 1;
   out_4284659763483957586[51] = 0;
   out_4284659763483957586[52] = 0;
   out_4284659763483957586[53] = 1;
}
void h_13(double *state, double *unused, double *out_7717333002027547222) {
   out_7717333002027547222[0] = state[3];
   out_7717333002027547222[1] = state[4];
   out_7717333002027547222[2] = state[5];
}
void H_13(double *state, double *unused, double *out_8981441223804981905) {
   out_8981441223804981905[0] = 0;
   out_8981441223804981905[1] = 0;
   out_8981441223804981905[2] = 0;
   out_8981441223804981905[3] = 1;
   out_8981441223804981905[4] = 0;
   out_8981441223804981905[5] = 0;
   out_8981441223804981905[6] = 0;
   out_8981441223804981905[7] = 0;
   out_8981441223804981905[8] = 0;
   out_8981441223804981905[9] = 0;
   out_8981441223804981905[10] = 0;
   out_8981441223804981905[11] = 0;
   out_8981441223804981905[12] = 0;
   out_8981441223804981905[13] = 0;
   out_8981441223804981905[14] = 0;
   out_8981441223804981905[15] = 0;
   out_8981441223804981905[16] = 0;
   out_8981441223804981905[17] = 0;
   out_8981441223804981905[18] = 0;
   out_8981441223804981905[19] = 0;
   out_8981441223804981905[20] = 0;
   out_8981441223804981905[21] = 0;
   out_8981441223804981905[22] = 1;
   out_8981441223804981905[23] = 0;
   out_8981441223804981905[24] = 0;
   out_8981441223804981905[25] = 0;
   out_8981441223804981905[26] = 0;
   out_8981441223804981905[27] = 0;
   out_8981441223804981905[28] = 0;
   out_8981441223804981905[29] = 0;
   out_8981441223804981905[30] = 0;
   out_8981441223804981905[31] = 0;
   out_8981441223804981905[32] = 0;
   out_8981441223804981905[33] = 0;
   out_8981441223804981905[34] = 0;
   out_8981441223804981905[35] = 0;
   out_8981441223804981905[36] = 0;
   out_8981441223804981905[37] = 0;
   out_8981441223804981905[38] = 0;
   out_8981441223804981905[39] = 0;
   out_8981441223804981905[40] = 0;
   out_8981441223804981905[41] = 1;
   out_8981441223804981905[42] = 0;
   out_8981441223804981905[43] = 0;
   out_8981441223804981905[44] = 0;
   out_8981441223804981905[45] = 0;
   out_8981441223804981905[46] = 0;
   out_8981441223804981905[47] = 0;
   out_8981441223804981905[48] = 0;
   out_8981441223804981905[49] = 0;
   out_8981441223804981905[50] = 0;
   out_8981441223804981905[51] = 0;
   out_8981441223804981905[52] = 0;
   out_8981441223804981905[53] = 0;
}
void h_14(double *state, double *unused, double *out_1399123158254270515) {
   out_1399123158254270515[0] = state[6];
   out_1399123158254270515[1] = state[7];
   out_1399123158254270515[2] = state[8];
}
void H_14(double *state, double *unused, double *out_8230474192797830177) {
   out_8230474192797830177[0] = 0;
   out_8230474192797830177[1] = 0;
   out_8230474192797830177[2] = 0;
   out_8230474192797830177[3] = 0;
   out_8230474192797830177[4] = 0;
   out_8230474192797830177[5] = 0;
   out_8230474192797830177[6] = 1;
   out_8230474192797830177[7] = 0;
   out_8230474192797830177[8] = 0;
   out_8230474192797830177[9] = 0;
   out_8230474192797830177[10] = 0;
   out_8230474192797830177[11] = 0;
   out_8230474192797830177[12] = 0;
   out_8230474192797830177[13] = 0;
   out_8230474192797830177[14] = 0;
   out_8230474192797830177[15] = 0;
   out_8230474192797830177[16] = 0;
   out_8230474192797830177[17] = 0;
   out_8230474192797830177[18] = 0;
   out_8230474192797830177[19] = 0;
   out_8230474192797830177[20] = 0;
   out_8230474192797830177[21] = 0;
   out_8230474192797830177[22] = 0;
   out_8230474192797830177[23] = 0;
   out_8230474192797830177[24] = 0;
   out_8230474192797830177[25] = 1;
   out_8230474192797830177[26] = 0;
   out_8230474192797830177[27] = 0;
   out_8230474192797830177[28] = 0;
   out_8230474192797830177[29] = 0;
   out_8230474192797830177[30] = 0;
   out_8230474192797830177[31] = 0;
   out_8230474192797830177[32] = 0;
   out_8230474192797830177[33] = 0;
   out_8230474192797830177[34] = 0;
   out_8230474192797830177[35] = 0;
   out_8230474192797830177[36] = 0;
   out_8230474192797830177[37] = 0;
   out_8230474192797830177[38] = 0;
   out_8230474192797830177[39] = 0;
   out_8230474192797830177[40] = 0;
   out_8230474192797830177[41] = 0;
   out_8230474192797830177[42] = 0;
   out_8230474192797830177[43] = 0;
   out_8230474192797830177[44] = 1;
   out_8230474192797830177[45] = 0;
   out_8230474192797830177[46] = 0;
   out_8230474192797830177[47] = 0;
   out_8230474192797830177[48] = 0;
   out_8230474192797830177[49] = 0;
   out_8230474192797830177[50] = 0;
   out_8230474192797830177[51] = 0;
   out_8230474192797830177[52] = 0;
   out_8230474192797830177[53] = 0;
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
void pose_err_fun(double *nom_x, double *delta_x, double *out_943818895446834990) {
  err_fun(nom_x, delta_x, out_943818895446834990);
}
void pose_inv_err_fun(double *nom_x, double *true_x, double *out_588032843607569843) {
  inv_err_fun(nom_x, true_x, out_588032843607569843);
}
void pose_H_mod_fun(double *state, double *out_8072727750478533771) {
  H_mod_fun(state, out_8072727750478533771);
}
void pose_f_fun(double *state, double dt, double *out_5768713683465338587) {
  f_fun(state,  dt, out_5768713683465338587);
}
void pose_F_fun(double *state, double dt, double *out_5615440754110996009) {
  F_fun(state,  dt, out_5615440754110996009);
}
void pose_h_4(double *state, double *unused, double *out_6325643168558632571) {
  h_4(state, unused, out_6325643168558632571);
}
void pose_H_4(double *state, double *unused, double *out_6253029024572236910) {
  H_4(state, unused, out_6253029024572236910);
}
void pose_h_10(double *state, double *unused, double *out_2494180351787763756) {
  h_10(state, unused, out_2494180351787763756);
}
void pose_H_10(double *state, double *unused, double *out_4284659763483957586) {
  H_10(state, unused, out_4284659763483957586);
}
void pose_h_13(double *state, double *unused, double *out_7717333002027547222) {
  h_13(state, unused, out_7717333002027547222);
}
void pose_H_13(double *state, double *unused, double *out_8981441223804981905) {
  H_13(state, unused, out_8981441223804981905);
}
void pose_h_14(double *state, double *unused, double *out_1399123158254270515) {
  h_14(state, unused, out_1399123158254270515);
}
void pose_H_14(double *state, double *unused, double *out_8230474192797830177) {
  H_14(state, unused, out_8230474192797830177);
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

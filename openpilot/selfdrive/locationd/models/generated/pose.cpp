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
void err_fun(double *nom_x, double *delta_x, double *out_9216583109696954003) {
   out_9216583109696954003[0] = delta_x[0] + nom_x[0];
   out_9216583109696954003[1] = delta_x[1] + nom_x[1];
   out_9216583109696954003[2] = delta_x[2] + nom_x[2];
   out_9216583109696954003[3] = delta_x[3] + nom_x[3];
   out_9216583109696954003[4] = delta_x[4] + nom_x[4];
   out_9216583109696954003[5] = delta_x[5] + nom_x[5];
   out_9216583109696954003[6] = delta_x[6] + nom_x[6];
   out_9216583109696954003[7] = delta_x[7] + nom_x[7];
   out_9216583109696954003[8] = delta_x[8] + nom_x[8];
   out_9216583109696954003[9] = delta_x[9] + nom_x[9];
   out_9216583109696954003[10] = delta_x[10] + nom_x[10];
   out_9216583109696954003[11] = delta_x[11] + nom_x[11];
   out_9216583109696954003[12] = delta_x[12] + nom_x[12];
   out_9216583109696954003[13] = delta_x[13] + nom_x[13];
   out_9216583109696954003[14] = delta_x[14] + nom_x[14];
   out_9216583109696954003[15] = delta_x[15] + nom_x[15];
   out_9216583109696954003[16] = delta_x[16] + nom_x[16];
   out_9216583109696954003[17] = delta_x[17] + nom_x[17];
}
void inv_err_fun(double *nom_x, double *true_x, double *out_2167481693381500202) {
   out_2167481693381500202[0] = -nom_x[0] + true_x[0];
   out_2167481693381500202[1] = -nom_x[1] + true_x[1];
   out_2167481693381500202[2] = -nom_x[2] + true_x[2];
   out_2167481693381500202[3] = -nom_x[3] + true_x[3];
   out_2167481693381500202[4] = -nom_x[4] + true_x[4];
   out_2167481693381500202[5] = -nom_x[5] + true_x[5];
   out_2167481693381500202[6] = -nom_x[6] + true_x[6];
   out_2167481693381500202[7] = -nom_x[7] + true_x[7];
   out_2167481693381500202[8] = -nom_x[8] + true_x[8];
   out_2167481693381500202[9] = -nom_x[9] + true_x[9];
   out_2167481693381500202[10] = -nom_x[10] + true_x[10];
   out_2167481693381500202[11] = -nom_x[11] + true_x[11];
   out_2167481693381500202[12] = -nom_x[12] + true_x[12];
   out_2167481693381500202[13] = -nom_x[13] + true_x[13];
   out_2167481693381500202[14] = -nom_x[14] + true_x[14];
   out_2167481693381500202[15] = -nom_x[15] + true_x[15];
   out_2167481693381500202[16] = -nom_x[16] + true_x[16];
   out_2167481693381500202[17] = -nom_x[17] + true_x[17];
}
void H_mod_fun(double *state, double *out_4437735939813000897) {
   out_4437735939813000897[0] = 1.0;
   out_4437735939813000897[1] = 0.0;
   out_4437735939813000897[2] = 0.0;
   out_4437735939813000897[3] = 0.0;
   out_4437735939813000897[4] = 0.0;
   out_4437735939813000897[5] = 0.0;
   out_4437735939813000897[6] = 0.0;
   out_4437735939813000897[7] = 0.0;
   out_4437735939813000897[8] = 0.0;
   out_4437735939813000897[9] = 0.0;
   out_4437735939813000897[10] = 0.0;
   out_4437735939813000897[11] = 0.0;
   out_4437735939813000897[12] = 0.0;
   out_4437735939813000897[13] = 0.0;
   out_4437735939813000897[14] = 0.0;
   out_4437735939813000897[15] = 0.0;
   out_4437735939813000897[16] = 0.0;
   out_4437735939813000897[17] = 0.0;
   out_4437735939813000897[18] = 0.0;
   out_4437735939813000897[19] = 1.0;
   out_4437735939813000897[20] = 0.0;
   out_4437735939813000897[21] = 0.0;
   out_4437735939813000897[22] = 0.0;
   out_4437735939813000897[23] = 0.0;
   out_4437735939813000897[24] = 0.0;
   out_4437735939813000897[25] = 0.0;
   out_4437735939813000897[26] = 0.0;
   out_4437735939813000897[27] = 0.0;
   out_4437735939813000897[28] = 0.0;
   out_4437735939813000897[29] = 0.0;
   out_4437735939813000897[30] = 0.0;
   out_4437735939813000897[31] = 0.0;
   out_4437735939813000897[32] = 0.0;
   out_4437735939813000897[33] = 0.0;
   out_4437735939813000897[34] = 0.0;
   out_4437735939813000897[35] = 0.0;
   out_4437735939813000897[36] = 0.0;
   out_4437735939813000897[37] = 0.0;
   out_4437735939813000897[38] = 1.0;
   out_4437735939813000897[39] = 0.0;
   out_4437735939813000897[40] = 0.0;
   out_4437735939813000897[41] = 0.0;
   out_4437735939813000897[42] = 0.0;
   out_4437735939813000897[43] = 0.0;
   out_4437735939813000897[44] = 0.0;
   out_4437735939813000897[45] = 0.0;
   out_4437735939813000897[46] = 0.0;
   out_4437735939813000897[47] = 0.0;
   out_4437735939813000897[48] = 0.0;
   out_4437735939813000897[49] = 0.0;
   out_4437735939813000897[50] = 0.0;
   out_4437735939813000897[51] = 0.0;
   out_4437735939813000897[52] = 0.0;
   out_4437735939813000897[53] = 0.0;
   out_4437735939813000897[54] = 0.0;
   out_4437735939813000897[55] = 0.0;
   out_4437735939813000897[56] = 0.0;
   out_4437735939813000897[57] = 1.0;
   out_4437735939813000897[58] = 0.0;
   out_4437735939813000897[59] = 0.0;
   out_4437735939813000897[60] = 0.0;
   out_4437735939813000897[61] = 0.0;
   out_4437735939813000897[62] = 0.0;
   out_4437735939813000897[63] = 0.0;
   out_4437735939813000897[64] = 0.0;
   out_4437735939813000897[65] = 0.0;
   out_4437735939813000897[66] = 0.0;
   out_4437735939813000897[67] = 0.0;
   out_4437735939813000897[68] = 0.0;
   out_4437735939813000897[69] = 0.0;
   out_4437735939813000897[70] = 0.0;
   out_4437735939813000897[71] = 0.0;
   out_4437735939813000897[72] = 0.0;
   out_4437735939813000897[73] = 0.0;
   out_4437735939813000897[74] = 0.0;
   out_4437735939813000897[75] = 0.0;
   out_4437735939813000897[76] = 1.0;
   out_4437735939813000897[77] = 0.0;
   out_4437735939813000897[78] = 0.0;
   out_4437735939813000897[79] = 0.0;
   out_4437735939813000897[80] = 0.0;
   out_4437735939813000897[81] = 0.0;
   out_4437735939813000897[82] = 0.0;
   out_4437735939813000897[83] = 0.0;
   out_4437735939813000897[84] = 0.0;
   out_4437735939813000897[85] = 0.0;
   out_4437735939813000897[86] = 0.0;
   out_4437735939813000897[87] = 0.0;
   out_4437735939813000897[88] = 0.0;
   out_4437735939813000897[89] = 0.0;
   out_4437735939813000897[90] = 0.0;
   out_4437735939813000897[91] = 0.0;
   out_4437735939813000897[92] = 0.0;
   out_4437735939813000897[93] = 0.0;
   out_4437735939813000897[94] = 0.0;
   out_4437735939813000897[95] = 1.0;
   out_4437735939813000897[96] = 0.0;
   out_4437735939813000897[97] = 0.0;
   out_4437735939813000897[98] = 0.0;
   out_4437735939813000897[99] = 0.0;
   out_4437735939813000897[100] = 0.0;
   out_4437735939813000897[101] = 0.0;
   out_4437735939813000897[102] = 0.0;
   out_4437735939813000897[103] = 0.0;
   out_4437735939813000897[104] = 0.0;
   out_4437735939813000897[105] = 0.0;
   out_4437735939813000897[106] = 0.0;
   out_4437735939813000897[107] = 0.0;
   out_4437735939813000897[108] = 0.0;
   out_4437735939813000897[109] = 0.0;
   out_4437735939813000897[110] = 0.0;
   out_4437735939813000897[111] = 0.0;
   out_4437735939813000897[112] = 0.0;
   out_4437735939813000897[113] = 0.0;
   out_4437735939813000897[114] = 1.0;
   out_4437735939813000897[115] = 0.0;
   out_4437735939813000897[116] = 0.0;
   out_4437735939813000897[117] = 0.0;
   out_4437735939813000897[118] = 0.0;
   out_4437735939813000897[119] = 0.0;
   out_4437735939813000897[120] = 0.0;
   out_4437735939813000897[121] = 0.0;
   out_4437735939813000897[122] = 0.0;
   out_4437735939813000897[123] = 0.0;
   out_4437735939813000897[124] = 0.0;
   out_4437735939813000897[125] = 0.0;
   out_4437735939813000897[126] = 0.0;
   out_4437735939813000897[127] = 0.0;
   out_4437735939813000897[128] = 0.0;
   out_4437735939813000897[129] = 0.0;
   out_4437735939813000897[130] = 0.0;
   out_4437735939813000897[131] = 0.0;
   out_4437735939813000897[132] = 0.0;
   out_4437735939813000897[133] = 1.0;
   out_4437735939813000897[134] = 0.0;
   out_4437735939813000897[135] = 0.0;
   out_4437735939813000897[136] = 0.0;
   out_4437735939813000897[137] = 0.0;
   out_4437735939813000897[138] = 0.0;
   out_4437735939813000897[139] = 0.0;
   out_4437735939813000897[140] = 0.0;
   out_4437735939813000897[141] = 0.0;
   out_4437735939813000897[142] = 0.0;
   out_4437735939813000897[143] = 0.0;
   out_4437735939813000897[144] = 0.0;
   out_4437735939813000897[145] = 0.0;
   out_4437735939813000897[146] = 0.0;
   out_4437735939813000897[147] = 0.0;
   out_4437735939813000897[148] = 0.0;
   out_4437735939813000897[149] = 0.0;
   out_4437735939813000897[150] = 0.0;
   out_4437735939813000897[151] = 0.0;
   out_4437735939813000897[152] = 1.0;
   out_4437735939813000897[153] = 0.0;
   out_4437735939813000897[154] = 0.0;
   out_4437735939813000897[155] = 0.0;
   out_4437735939813000897[156] = 0.0;
   out_4437735939813000897[157] = 0.0;
   out_4437735939813000897[158] = 0.0;
   out_4437735939813000897[159] = 0.0;
   out_4437735939813000897[160] = 0.0;
   out_4437735939813000897[161] = 0.0;
   out_4437735939813000897[162] = 0.0;
   out_4437735939813000897[163] = 0.0;
   out_4437735939813000897[164] = 0.0;
   out_4437735939813000897[165] = 0.0;
   out_4437735939813000897[166] = 0.0;
   out_4437735939813000897[167] = 0.0;
   out_4437735939813000897[168] = 0.0;
   out_4437735939813000897[169] = 0.0;
   out_4437735939813000897[170] = 0.0;
   out_4437735939813000897[171] = 1.0;
   out_4437735939813000897[172] = 0.0;
   out_4437735939813000897[173] = 0.0;
   out_4437735939813000897[174] = 0.0;
   out_4437735939813000897[175] = 0.0;
   out_4437735939813000897[176] = 0.0;
   out_4437735939813000897[177] = 0.0;
   out_4437735939813000897[178] = 0.0;
   out_4437735939813000897[179] = 0.0;
   out_4437735939813000897[180] = 0.0;
   out_4437735939813000897[181] = 0.0;
   out_4437735939813000897[182] = 0.0;
   out_4437735939813000897[183] = 0.0;
   out_4437735939813000897[184] = 0.0;
   out_4437735939813000897[185] = 0.0;
   out_4437735939813000897[186] = 0.0;
   out_4437735939813000897[187] = 0.0;
   out_4437735939813000897[188] = 0.0;
   out_4437735939813000897[189] = 0.0;
   out_4437735939813000897[190] = 1.0;
   out_4437735939813000897[191] = 0.0;
   out_4437735939813000897[192] = 0.0;
   out_4437735939813000897[193] = 0.0;
   out_4437735939813000897[194] = 0.0;
   out_4437735939813000897[195] = 0.0;
   out_4437735939813000897[196] = 0.0;
   out_4437735939813000897[197] = 0.0;
   out_4437735939813000897[198] = 0.0;
   out_4437735939813000897[199] = 0.0;
   out_4437735939813000897[200] = 0.0;
   out_4437735939813000897[201] = 0.0;
   out_4437735939813000897[202] = 0.0;
   out_4437735939813000897[203] = 0.0;
   out_4437735939813000897[204] = 0.0;
   out_4437735939813000897[205] = 0.0;
   out_4437735939813000897[206] = 0.0;
   out_4437735939813000897[207] = 0.0;
   out_4437735939813000897[208] = 0.0;
   out_4437735939813000897[209] = 1.0;
   out_4437735939813000897[210] = 0.0;
   out_4437735939813000897[211] = 0.0;
   out_4437735939813000897[212] = 0.0;
   out_4437735939813000897[213] = 0.0;
   out_4437735939813000897[214] = 0.0;
   out_4437735939813000897[215] = 0.0;
   out_4437735939813000897[216] = 0.0;
   out_4437735939813000897[217] = 0.0;
   out_4437735939813000897[218] = 0.0;
   out_4437735939813000897[219] = 0.0;
   out_4437735939813000897[220] = 0.0;
   out_4437735939813000897[221] = 0.0;
   out_4437735939813000897[222] = 0.0;
   out_4437735939813000897[223] = 0.0;
   out_4437735939813000897[224] = 0.0;
   out_4437735939813000897[225] = 0.0;
   out_4437735939813000897[226] = 0.0;
   out_4437735939813000897[227] = 0.0;
   out_4437735939813000897[228] = 1.0;
   out_4437735939813000897[229] = 0.0;
   out_4437735939813000897[230] = 0.0;
   out_4437735939813000897[231] = 0.0;
   out_4437735939813000897[232] = 0.0;
   out_4437735939813000897[233] = 0.0;
   out_4437735939813000897[234] = 0.0;
   out_4437735939813000897[235] = 0.0;
   out_4437735939813000897[236] = 0.0;
   out_4437735939813000897[237] = 0.0;
   out_4437735939813000897[238] = 0.0;
   out_4437735939813000897[239] = 0.0;
   out_4437735939813000897[240] = 0.0;
   out_4437735939813000897[241] = 0.0;
   out_4437735939813000897[242] = 0.0;
   out_4437735939813000897[243] = 0.0;
   out_4437735939813000897[244] = 0.0;
   out_4437735939813000897[245] = 0.0;
   out_4437735939813000897[246] = 0.0;
   out_4437735939813000897[247] = 1.0;
   out_4437735939813000897[248] = 0.0;
   out_4437735939813000897[249] = 0.0;
   out_4437735939813000897[250] = 0.0;
   out_4437735939813000897[251] = 0.0;
   out_4437735939813000897[252] = 0.0;
   out_4437735939813000897[253] = 0.0;
   out_4437735939813000897[254] = 0.0;
   out_4437735939813000897[255] = 0.0;
   out_4437735939813000897[256] = 0.0;
   out_4437735939813000897[257] = 0.0;
   out_4437735939813000897[258] = 0.0;
   out_4437735939813000897[259] = 0.0;
   out_4437735939813000897[260] = 0.0;
   out_4437735939813000897[261] = 0.0;
   out_4437735939813000897[262] = 0.0;
   out_4437735939813000897[263] = 0.0;
   out_4437735939813000897[264] = 0.0;
   out_4437735939813000897[265] = 0.0;
   out_4437735939813000897[266] = 1.0;
   out_4437735939813000897[267] = 0.0;
   out_4437735939813000897[268] = 0.0;
   out_4437735939813000897[269] = 0.0;
   out_4437735939813000897[270] = 0.0;
   out_4437735939813000897[271] = 0.0;
   out_4437735939813000897[272] = 0.0;
   out_4437735939813000897[273] = 0.0;
   out_4437735939813000897[274] = 0.0;
   out_4437735939813000897[275] = 0.0;
   out_4437735939813000897[276] = 0.0;
   out_4437735939813000897[277] = 0.0;
   out_4437735939813000897[278] = 0.0;
   out_4437735939813000897[279] = 0.0;
   out_4437735939813000897[280] = 0.0;
   out_4437735939813000897[281] = 0.0;
   out_4437735939813000897[282] = 0.0;
   out_4437735939813000897[283] = 0.0;
   out_4437735939813000897[284] = 0.0;
   out_4437735939813000897[285] = 1.0;
   out_4437735939813000897[286] = 0.0;
   out_4437735939813000897[287] = 0.0;
   out_4437735939813000897[288] = 0.0;
   out_4437735939813000897[289] = 0.0;
   out_4437735939813000897[290] = 0.0;
   out_4437735939813000897[291] = 0.0;
   out_4437735939813000897[292] = 0.0;
   out_4437735939813000897[293] = 0.0;
   out_4437735939813000897[294] = 0.0;
   out_4437735939813000897[295] = 0.0;
   out_4437735939813000897[296] = 0.0;
   out_4437735939813000897[297] = 0.0;
   out_4437735939813000897[298] = 0.0;
   out_4437735939813000897[299] = 0.0;
   out_4437735939813000897[300] = 0.0;
   out_4437735939813000897[301] = 0.0;
   out_4437735939813000897[302] = 0.0;
   out_4437735939813000897[303] = 0.0;
   out_4437735939813000897[304] = 1.0;
   out_4437735939813000897[305] = 0.0;
   out_4437735939813000897[306] = 0.0;
   out_4437735939813000897[307] = 0.0;
   out_4437735939813000897[308] = 0.0;
   out_4437735939813000897[309] = 0.0;
   out_4437735939813000897[310] = 0.0;
   out_4437735939813000897[311] = 0.0;
   out_4437735939813000897[312] = 0.0;
   out_4437735939813000897[313] = 0.0;
   out_4437735939813000897[314] = 0.0;
   out_4437735939813000897[315] = 0.0;
   out_4437735939813000897[316] = 0.0;
   out_4437735939813000897[317] = 0.0;
   out_4437735939813000897[318] = 0.0;
   out_4437735939813000897[319] = 0.0;
   out_4437735939813000897[320] = 0.0;
   out_4437735939813000897[321] = 0.0;
   out_4437735939813000897[322] = 0.0;
   out_4437735939813000897[323] = 1.0;
}
void f_fun(double *state, double dt, double *out_3957796462437729436) {
   out_3957796462437729436[0] = atan2((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), -(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]));
   out_3957796462437729436[1] = asin(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]));
   out_3957796462437729436[2] = atan2(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), -(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]));
   out_3957796462437729436[3] = dt*state[12] + state[3];
   out_3957796462437729436[4] = dt*state[13] + state[4];
   out_3957796462437729436[5] = dt*state[14] + state[5];
   out_3957796462437729436[6] = state[6];
   out_3957796462437729436[7] = state[7];
   out_3957796462437729436[8] = state[8];
   out_3957796462437729436[9] = state[9];
   out_3957796462437729436[10] = state[10];
   out_3957796462437729436[11] = state[11];
   out_3957796462437729436[12] = state[12];
   out_3957796462437729436[13] = state[13];
   out_3957796462437729436[14] = state[14];
   out_3957796462437729436[15] = state[15];
   out_3957796462437729436[16] = state[16];
   out_3957796462437729436[17] = state[17];
}
void F_fun(double *state, double dt, double *out_6973067996849647153) {
   out_6973067996849647153[0] = ((-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*cos(state[0])*cos(state[1]) - sin(state[0])*cos(dt*state[6])*cos(dt*state[7])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + ((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*cos(state[0])*cos(state[1]) - sin(dt*state[6])*sin(state[0])*cos(dt*state[7])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_6973067996849647153[1] = ((-sin(dt*state[6])*sin(dt*state[8]) - sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*cos(state[1]) - (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*sin(state[1]) - sin(state[1])*cos(dt*state[6])*cos(dt*state[7])*cos(state[0]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*sin(state[1]) + (-sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) + sin(dt*state[8])*cos(dt*state[6]))*cos(state[1]) - sin(dt*state[6])*sin(state[1])*cos(dt*state[7])*cos(state[0]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_6973067996849647153[2] = 0;
   out_6973067996849647153[3] = 0;
   out_6973067996849647153[4] = 0;
   out_6973067996849647153[5] = 0;
   out_6973067996849647153[6] = (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(dt*cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*sin(dt*state[8]) - dt*sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-dt*sin(dt*state[6])*cos(dt*state[8]) + dt*sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) - dt*cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (dt*sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_6973067996849647153[7] = (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[6])*sin(dt*state[7])*cos(state[0])*cos(state[1]) + dt*sin(dt*state[6])*sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) - dt*sin(dt*state[6])*sin(state[1])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[7])*cos(dt*state[6])*cos(state[0])*cos(state[1]) + dt*sin(dt*state[8])*sin(state[0])*cos(dt*state[6])*cos(dt*state[7])*cos(state[1]) - dt*sin(state[1])*cos(dt*state[6])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_6973067996849647153[8] = ((dt*sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + dt*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (dt*sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + ((dt*sin(dt*state[6])*sin(dt*state[8]) + dt*sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*cos(dt*state[8]) + dt*sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_6973067996849647153[9] = 0;
   out_6973067996849647153[10] = 0;
   out_6973067996849647153[11] = 0;
   out_6973067996849647153[12] = 0;
   out_6973067996849647153[13] = 0;
   out_6973067996849647153[14] = 0;
   out_6973067996849647153[15] = 0;
   out_6973067996849647153[16] = 0;
   out_6973067996849647153[17] = 0;
   out_6973067996849647153[18] = (-sin(dt*state[7])*sin(state[0])*cos(state[1]) - sin(dt*state[8])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_6973067996849647153[19] = (-sin(dt*state[7])*sin(state[1])*cos(state[0]) + sin(dt*state[8])*sin(state[0])*sin(state[1])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_6973067996849647153[20] = 0;
   out_6973067996849647153[21] = 0;
   out_6973067996849647153[22] = 0;
   out_6973067996849647153[23] = 0;
   out_6973067996849647153[24] = 0;
   out_6973067996849647153[25] = (dt*sin(dt*state[7])*sin(dt*state[8])*sin(state[0])*cos(state[1]) - dt*sin(dt*state[7])*sin(state[1])*cos(dt*state[8]) + dt*cos(dt*state[7])*cos(state[0])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_6973067996849647153[26] = (-dt*sin(dt*state[8])*sin(state[1])*cos(dt*state[7]) - dt*sin(state[0])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_6973067996849647153[27] = 0;
   out_6973067996849647153[28] = 0;
   out_6973067996849647153[29] = 0;
   out_6973067996849647153[30] = 0;
   out_6973067996849647153[31] = 0;
   out_6973067996849647153[32] = 0;
   out_6973067996849647153[33] = 0;
   out_6973067996849647153[34] = 0;
   out_6973067996849647153[35] = 0;
   out_6973067996849647153[36] = ((sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[7]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[7]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_6973067996849647153[37] = (-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(-sin(dt*state[7])*sin(state[2])*cos(state[0])*cos(state[1]) + sin(dt*state[8])*sin(state[0])*sin(state[2])*cos(dt*state[7])*cos(state[1]) - sin(state[1])*sin(state[2])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*(-sin(dt*state[7])*cos(state[0])*cos(state[1])*cos(state[2]) + sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1])*cos(state[2]) - sin(state[1])*cos(dt*state[7])*cos(dt*state[8])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_6973067996849647153[38] = ((-sin(state[0])*sin(state[2]) - sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (-sin(state[0])*sin(state[1])*sin(state[2]) - cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_6973067996849647153[39] = 0;
   out_6973067996849647153[40] = 0;
   out_6973067996849647153[41] = 0;
   out_6973067996849647153[42] = 0;
   out_6973067996849647153[43] = (-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(dt*(sin(state[0])*cos(state[2]) - sin(state[1])*sin(state[2])*cos(state[0]))*cos(dt*state[7]) - dt*(sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[7])*sin(dt*state[8]) - dt*sin(dt*state[7])*sin(state[2])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*(dt*(-sin(state[0])*sin(state[2]) - sin(state[1])*cos(state[0])*cos(state[2]))*cos(dt*state[7]) - dt*(sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[7])*sin(dt*state[8]) - dt*sin(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_6973067996849647153[44] = (dt*(sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*cos(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*sin(state[2])*cos(dt*state[7])*cos(state[1]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + (dt*(sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*cos(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[7])*cos(state[1])*cos(state[2]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_6973067996849647153[45] = 0;
   out_6973067996849647153[46] = 0;
   out_6973067996849647153[47] = 0;
   out_6973067996849647153[48] = 0;
   out_6973067996849647153[49] = 0;
   out_6973067996849647153[50] = 0;
   out_6973067996849647153[51] = 0;
   out_6973067996849647153[52] = 0;
   out_6973067996849647153[53] = 0;
   out_6973067996849647153[54] = 0;
   out_6973067996849647153[55] = 0;
   out_6973067996849647153[56] = 0;
   out_6973067996849647153[57] = 1;
   out_6973067996849647153[58] = 0;
   out_6973067996849647153[59] = 0;
   out_6973067996849647153[60] = 0;
   out_6973067996849647153[61] = 0;
   out_6973067996849647153[62] = 0;
   out_6973067996849647153[63] = 0;
   out_6973067996849647153[64] = 0;
   out_6973067996849647153[65] = 0;
   out_6973067996849647153[66] = dt;
   out_6973067996849647153[67] = 0;
   out_6973067996849647153[68] = 0;
   out_6973067996849647153[69] = 0;
   out_6973067996849647153[70] = 0;
   out_6973067996849647153[71] = 0;
   out_6973067996849647153[72] = 0;
   out_6973067996849647153[73] = 0;
   out_6973067996849647153[74] = 0;
   out_6973067996849647153[75] = 0;
   out_6973067996849647153[76] = 1;
   out_6973067996849647153[77] = 0;
   out_6973067996849647153[78] = 0;
   out_6973067996849647153[79] = 0;
   out_6973067996849647153[80] = 0;
   out_6973067996849647153[81] = 0;
   out_6973067996849647153[82] = 0;
   out_6973067996849647153[83] = 0;
   out_6973067996849647153[84] = 0;
   out_6973067996849647153[85] = dt;
   out_6973067996849647153[86] = 0;
   out_6973067996849647153[87] = 0;
   out_6973067996849647153[88] = 0;
   out_6973067996849647153[89] = 0;
   out_6973067996849647153[90] = 0;
   out_6973067996849647153[91] = 0;
   out_6973067996849647153[92] = 0;
   out_6973067996849647153[93] = 0;
   out_6973067996849647153[94] = 0;
   out_6973067996849647153[95] = 1;
   out_6973067996849647153[96] = 0;
   out_6973067996849647153[97] = 0;
   out_6973067996849647153[98] = 0;
   out_6973067996849647153[99] = 0;
   out_6973067996849647153[100] = 0;
   out_6973067996849647153[101] = 0;
   out_6973067996849647153[102] = 0;
   out_6973067996849647153[103] = 0;
   out_6973067996849647153[104] = dt;
   out_6973067996849647153[105] = 0;
   out_6973067996849647153[106] = 0;
   out_6973067996849647153[107] = 0;
   out_6973067996849647153[108] = 0;
   out_6973067996849647153[109] = 0;
   out_6973067996849647153[110] = 0;
   out_6973067996849647153[111] = 0;
   out_6973067996849647153[112] = 0;
   out_6973067996849647153[113] = 0;
   out_6973067996849647153[114] = 1;
   out_6973067996849647153[115] = 0;
   out_6973067996849647153[116] = 0;
   out_6973067996849647153[117] = 0;
   out_6973067996849647153[118] = 0;
   out_6973067996849647153[119] = 0;
   out_6973067996849647153[120] = 0;
   out_6973067996849647153[121] = 0;
   out_6973067996849647153[122] = 0;
   out_6973067996849647153[123] = 0;
   out_6973067996849647153[124] = 0;
   out_6973067996849647153[125] = 0;
   out_6973067996849647153[126] = 0;
   out_6973067996849647153[127] = 0;
   out_6973067996849647153[128] = 0;
   out_6973067996849647153[129] = 0;
   out_6973067996849647153[130] = 0;
   out_6973067996849647153[131] = 0;
   out_6973067996849647153[132] = 0;
   out_6973067996849647153[133] = 1;
   out_6973067996849647153[134] = 0;
   out_6973067996849647153[135] = 0;
   out_6973067996849647153[136] = 0;
   out_6973067996849647153[137] = 0;
   out_6973067996849647153[138] = 0;
   out_6973067996849647153[139] = 0;
   out_6973067996849647153[140] = 0;
   out_6973067996849647153[141] = 0;
   out_6973067996849647153[142] = 0;
   out_6973067996849647153[143] = 0;
   out_6973067996849647153[144] = 0;
   out_6973067996849647153[145] = 0;
   out_6973067996849647153[146] = 0;
   out_6973067996849647153[147] = 0;
   out_6973067996849647153[148] = 0;
   out_6973067996849647153[149] = 0;
   out_6973067996849647153[150] = 0;
   out_6973067996849647153[151] = 0;
   out_6973067996849647153[152] = 1;
   out_6973067996849647153[153] = 0;
   out_6973067996849647153[154] = 0;
   out_6973067996849647153[155] = 0;
   out_6973067996849647153[156] = 0;
   out_6973067996849647153[157] = 0;
   out_6973067996849647153[158] = 0;
   out_6973067996849647153[159] = 0;
   out_6973067996849647153[160] = 0;
   out_6973067996849647153[161] = 0;
   out_6973067996849647153[162] = 0;
   out_6973067996849647153[163] = 0;
   out_6973067996849647153[164] = 0;
   out_6973067996849647153[165] = 0;
   out_6973067996849647153[166] = 0;
   out_6973067996849647153[167] = 0;
   out_6973067996849647153[168] = 0;
   out_6973067996849647153[169] = 0;
   out_6973067996849647153[170] = 0;
   out_6973067996849647153[171] = 1;
   out_6973067996849647153[172] = 0;
   out_6973067996849647153[173] = 0;
   out_6973067996849647153[174] = 0;
   out_6973067996849647153[175] = 0;
   out_6973067996849647153[176] = 0;
   out_6973067996849647153[177] = 0;
   out_6973067996849647153[178] = 0;
   out_6973067996849647153[179] = 0;
   out_6973067996849647153[180] = 0;
   out_6973067996849647153[181] = 0;
   out_6973067996849647153[182] = 0;
   out_6973067996849647153[183] = 0;
   out_6973067996849647153[184] = 0;
   out_6973067996849647153[185] = 0;
   out_6973067996849647153[186] = 0;
   out_6973067996849647153[187] = 0;
   out_6973067996849647153[188] = 0;
   out_6973067996849647153[189] = 0;
   out_6973067996849647153[190] = 1;
   out_6973067996849647153[191] = 0;
   out_6973067996849647153[192] = 0;
   out_6973067996849647153[193] = 0;
   out_6973067996849647153[194] = 0;
   out_6973067996849647153[195] = 0;
   out_6973067996849647153[196] = 0;
   out_6973067996849647153[197] = 0;
   out_6973067996849647153[198] = 0;
   out_6973067996849647153[199] = 0;
   out_6973067996849647153[200] = 0;
   out_6973067996849647153[201] = 0;
   out_6973067996849647153[202] = 0;
   out_6973067996849647153[203] = 0;
   out_6973067996849647153[204] = 0;
   out_6973067996849647153[205] = 0;
   out_6973067996849647153[206] = 0;
   out_6973067996849647153[207] = 0;
   out_6973067996849647153[208] = 0;
   out_6973067996849647153[209] = 1;
   out_6973067996849647153[210] = 0;
   out_6973067996849647153[211] = 0;
   out_6973067996849647153[212] = 0;
   out_6973067996849647153[213] = 0;
   out_6973067996849647153[214] = 0;
   out_6973067996849647153[215] = 0;
   out_6973067996849647153[216] = 0;
   out_6973067996849647153[217] = 0;
   out_6973067996849647153[218] = 0;
   out_6973067996849647153[219] = 0;
   out_6973067996849647153[220] = 0;
   out_6973067996849647153[221] = 0;
   out_6973067996849647153[222] = 0;
   out_6973067996849647153[223] = 0;
   out_6973067996849647153[224] = 0;
   out_6973067996849647153[225] = 0;
   out_6973067996849647153[226] = 0;
   out_6973067996849647153[227] = 0;
   out_6973067996849647153[228] = 1;
   out_6973067996849647153[229] = 0;
   out_6973067996849647153[230] = 0;
   out_6973067996849647153[231] = 0;
   out_6973067996849647153[232] = 0;
   out_6973067996849647153[233] = 0;
   out_6973067996849647153[234] = 0;
   out_6973067996849647153[235] = 0;
   out_6973067996849647153[236] = 0;
   out_6973067996849647153[237] = 0;
   out_6973067996849647153[238] = 0;
   out_6973067996849647153[239] = 0;
   out_6973067996849647153[240] = 0;
   out_6973067996849647153[241] = 0;
   out_6973067996849647153[242] = 0;
   out_6973067996849647153[243] = 0;
   out_6973067996849647153[244] = 0;
   out_6973067996849647153[245] = 0;
   out_6973067996849647153[246] = 0;
   out_6973067996849647153[247] = 1;
   out_6973067996849647153[248] = 0;
   out_6973067996849647153[249] = 0;
   out_6973067996849647153[250] = 0;
   out_6973067996849647153[251] = 0;
   out_6973067996849647153[252] = 0;
   out_6973067996849647153[253] = 0;
   out_6973067996849647153[254] = 0;
   out_6973067996849647153[255] = 0;
   out_6973067996849647153[256] = 0;
   out_6973067996849647153[257] = 0;
   out_6973067996849647153[258] = 0;
   out_6973067996849647153[259] = 0;
   out_6973067996849647153[260] = 0;
   out_6973067996849647153[261] = 0;
   out_6973067996849647153[262] = 0;
   out_6973067996849647153[263] = 0;
   out_6973067996849647153[264] = 0;
   out_6973067996849647153[265] = 0;
   out_6973067996849647153[266] = 1;
   out_6973067996849647153[267] = 0;
   out_6973067996849647153[268] = 0;
   out_6973067996849647153[269] = 0;
   out_6973067996849647153[270] = 0;
   out_6973067996849647153[271] = 0;
   out_6973067996849647153[272] = 0;
   out_6973067996849647153[273] = 0;
   out_6973067996849647153[274] = 0;
   out_6973067996849647153[275] = 0;
   out_6973067996849647153[276] = 0;
   out_6973067996849647153[277] = 0;
   out_6973067996849647153[278] = 0;
   out_6973067996849647153[279] = 0;
   out_6973067996849647153[280] = 0;
   out_6973067996849647153[281] = 0;
   out_6973067996849647153[282] = 0;
   out_6973067996849647153[283] = 0;
   out_6973067996849647153[284] = 0;
   out_6973067996849647153[285] = 1;
   out_6973067996849647153[286] = 0;
   out_6973067996849647153[287] = 0;
   out_6973067996849647153[288] = 0;
   out_6973067996849647153[289] = 0;
   out_6973067996849647153[290] = 0;
   out_6973067996849647153[291] = 0;
   out_6973067996849647153[292] = 0;
   out_6973067996849647153[293] = 0;
   out_6973067996849647153[294] = 0;
   out_6973067996849647153[295] = 0;
   out_6973067996849647153[296] = 0;
   out_6973067996849647153[297] = 0;
   out_6973067996849647153[298] = 0;
   out_6973067996849647153[299] = 0;
   out_6973067996849647153[300] = 0;
   out_6973067996849647153[301] = 0;
   out_6973067996849647153[302] = 0;
   out_6973067996849647153[303] = 0;
   out_6973067996849647153[304] = 1;
   out_6973067996849647153[305] = 0;
   out_6973067996849647153[306] = 0;
   out_6973067996849647153[307] = 0;
   out_6973067996849647153[308] = 0;
   out_6973067996849647153[309] = 0;
   out_6973067996849647153[310] = 0;
   out_6973067996849647153[311] = 0;
   out_6973067996849647153[312] = 0;
   out_6973067996849647153[313] = 0;
   out_6973067996849647153[314] = 0;
   out_6973067996849647153[315] = 0;
   out_6973067996849647153[316] = 0;
   out_6973067996849647153[317] = 0;
   out_6973067996849647153[318] = 0;
   out_6973067996849647153[319] = 0;
   out_6973067996849647153[320] = 0;
   out_6973067996849647153[321] = 0;
   out_6973067996849647153[322] = 0;
   out_6973067996849647153[323] = 1;
}
void h_4(double *state, double *unused, double *out_1023334201191299959) {
   out_1023334201191299959[0] = state[6] + state[9];
   out_1023334201191299959[1] = state[7] + state[10];
   out_1023334201191299959[2] = state[8] + state[11];
}
void H_4(double *state, double *unused, double *out_5760209889551607363) {
   out_5760209889551607363[0] = 0;
   out_5760209889551607363[1] = 0;
   out_5760209889551607363[2] = 0;
   out_5760209889551607363[3] = 0;
   out_5760209889551607363[4] = 0;
   out_5760209889551607363[5] = 0;
   out_5760209889551607363[6] = 1;
   out_5760209889551607363[7] = 0;
   out_5760209889551607363[8] = 0;
   out_5760209889551607363[9] = 1;
   out_5760209889551607363[10] = 0;
   out_5760209889551607363[11] = 0;
   out_5760209889551607363[12] = 0;
   out_5760209889551607363[13] = 0;
   out_5760209889551607363[14] = 0;
   out_5760209889551607363[15] = 0;
   out_5760209889551607363[16] = 0;
   out_5760209889551607363[17] = 0;
   out_5760209889551607363[18] = 0;
   out_5760209889551607363[19] = 0;
   out_5760209889551607363[20] = 0;
   out_5760209889551607363[21] = 0;
   out_5760209889551607363[22] = 0;
   out_5760209889551607363[23] = 0;
   out_5760209889551607363[24] = 0;
   out_5760209889551607363[25] = 1;
   out_5760209889551607363[26] = 0;
   out_5760209889551607363[27] = 0;
   out_5760209889551607363[28] = 1;
   out_5760209889551607363[29] = 0;
   out_5760209889551607363[30] = 0;
   out_5760209889551607363[31] = 0;
   out_5760209889551607363[32] = 0;
   out_5760209889551607363[33] = 0;
   out_5760209889551607363[34] = 0;
   out_5760209889551607363[35] = 0;
   out_5760209889551607363[36] = 0;
   out_5760209889551607363[37] = 0;
   out_5760209889551607363[38] = 0;
   out_5760209889551607363[39] = 0;
   out_5760209889551607363[40] = 0;
   out_5760209889551607363[41] = 0;
   out_5760209889551607363[42] = 0;
   out_5760209889551607363[43] = 0;
   out_5760209889551607363[44] = 1;
   out_5760209889551607363[45] = 0;
   out_5760209889551607363[46] = 0;
   out_5760209889551607363[47] = 1;
   out_5760209889551607363[48] = 0;
   out_5760209889551607363[49] = 0;
   out_5760209889551607363[50] = 0;
   out_5760209889551607363[51] = 0;
   out_5760209889551607363[52] = 0;
   out_5760209889551607363[53] = 0;
}
void h_10(double *state, double *unused, double *out_2504184705434952103) {
   out_2504184705434952103[0] = 9.8100000000000005*sin(state[1]) - state[4]*state[8] + state[5]*state[7] + state[12] + state[15];
   out_2504184705434952103[1] = -9.8100000000000005*sin(state[0])*cos(state[1]) + state[3]*state[8] - state[5]*state[6] + state[13] + state[16];
   out_2504184705434952103[2] = -9.8100000000000005*cos(state[0])*cos(state[1]) - state[3]*state[7] + state[4]*state[6] + state[14] + state[17];
}
void H_10(double *state, double *unused, double *out_3351750341368488463) {
   out_3351750341368488463[0] = 0;
   out_3351750341368488463[1] = 9.8100000000000005*cos(state[1]);
   out_3351750341368488463[2] = 0;
   out_3351750341368488463[3] = 0;
   out_3351750341368488463[4] = -state[8];
   out_3351750341368488463[5] = state[7];
   out_3351750341368488463[6] = 0;
   out_3351750341368488463[7] = state[5];
   out_3351750341368488463[8] = -state[4];
   out_3351750341368488463[9] = 0;
   out_3351750341368488463[10] = 0;
   out_3351750341368488463[11] = 0;
   out_3351750341368488463[12] = 1;
   out_3351750341368488463[13] = 0;
   out_3351750341368488463[14] = 0;
   out_3351750341368488463[15] = 1;
   out_3351750341368488463[16] = 0;
   out_3351750341368488463[17] = 0;
   out_3351750341368488463[18] = -9.8100000000000005*cos(state[0])*cos(state[1]);
   out_3351750341368488463[19] = 9.8100000000000005*sin(state[0])*sin(state[1]);
   out_3351750341368488463[20] = 0;
   out_3351750341368488463[21] = state[8];
   out_3351750341368488463[22] = 0;
   out_3351750341368488463[23] = -state[6];
   out_3351750341368488463[24] = -state[5];
   out_3351750341368488463[25] = 0;
   out_3351750341368488463[26] = state[3];
   out_3351750341368488463[27] = 0;
   out_3351750341368488463[28] = 0;
   out_3351750341368488463[29] = 0;
   out_3351750341368488463[30] = 0;
   out_3351750341368488463[31] = 1;
   out_3351750341368488463[32] = 0;
   out_3351750341368488463[33] = 0;
   out_3351750341368488463[34] = 1;
   out_3351750341368488463[35] = 0;
   out_3351750341368488463[36] = 9.8100000000000005*sin(state[0])*cos(state[1]);
   out_3351750341368488463[37] = 9.8100000000000005*sin(state[1])*cos(state[0]);
   out_3351750341368488463[38] = 0;
   out_3351750341368488463[39] = -state[7];
   out_3351750341368488463[40] = state[6];
   out_3351750341368488463[41] = 0;
   out_3351750341368488463[42] = state[4];
   out_3351750341368488463[43] = -state[3];
   out_3351750341368488463[44] = 0;
   out_3351750341368488463[45] = 0;
   out_3351750341368488463[46] = 0;
   out_3351750341368488463[47] = 0;
   out_3351750341368488463[48] = 0;
   out_3351750341368488463[49] = 0;
   out_3351750341368488463[50] = 1;
   out_3351750341368488463[51] = 0;
   out_3351750341368488463[52] = 0;
   out_3351750341368488463[53] = 1;
}
void h_13(double *state, double *unused, double *out_7122033934026262260) {
   out_7122033934026262260[0] = state[3];
   out_7122033934026262260[1] = state[4];
   out_7122033934026262260[2] = state[5];
}
void H_13(double *state, double *unused, double *out_2547936064219274562) {
   out_2547936064219274562[0] = 0;
   out_2547936064219274562[1] = 0;
   out_2547936064219274562[2] = 0;
   out_2547936064219274562[3] = 1;
   out_2547936064219274562[4] = 0;
   out_2547936064219274562[5] = 0;
   out_2547936064219274562[6] = 0;
   out_2547936064219274562[7] = 0;
   out_2547936064219274562[8] = 0;
   out_2547936064219274562[9] = 0;
   out_2547936064219274562[10] = 0;
   out_2547936064219274562[11] = 0;
   out_2547936064219274562[12] = 0;
   out_2547936064219274562[13] = 0;
   out_2547936064219274562[14] = 0;
   out_2547936064219274562[15] = 0;
   out_2547936064219274562[16] = 0;
   out_2547936064219274562[17] = 0;
   out_2547936064219274562[18] = 0;
   out_2547936064219274562[19] = 0;
   out_2547936064219274562[20] = 0;
   out_2547936064219274562[21] = 0;
   out_2547936064219274562[22] = 1;
   out_2547936064219274562[23] = 0;
   out_2547936064219274562[24] = 0;
   out_2547936064219274562[25] = 0;
   out_2547936064219274562[26] = 0;
   out_2547936064219274562[27] = 0;
   out_2547936064219274562[28] = 0;
   out_2547936064219274562[29] = 0;
   out_2547936064219274562[30] = 0;
   out_2547936064219274562[31] = 0;
   out_2547936064219274562[32] = 0;
   out_2547936064219274562[33] = 0;
   out_2547936064219274562[34] = 0;
   out_2547936064219274562[35] = 0;
   out_2547936064219274562[36] = 0;
   out_2547936064219274562[37] = 0;
   out_2547936064219274562[38] = 0;
   out_2547936064219274562[39] = 0;
   out_2547936064219274562[40] = 0;
   out_2547936064219274562[41] = 1;
   out_2547936064219274562[42] = 0;
   out_2547936064219274562[43] = 0;
   out_2547936064219274562[44] = 0;
   out_2547936064219274562[45] = 0;
   out_2547936064219274562[46] = 0;
   out_2547936064219274562[47] = 0;
   out_2547936064219274562[48] = 0;
   out_2547936064219274562[49] = 0;
   out_2547936064219274562[50] = 0;
   out_2547936064219274562[51] = 0;
   out_2547936064219274562[52] = 0;
   out_2547936064219274562[53] = 0;
}
void h_14(double *state, double *unused, double *out_3190443872996089872) {
   out_3190443872996089872[0] = state[6];
   out_3190443872996089872[1] = state[7];
   out_3190443872996089872[2] = state[8];
}
void H_14(double *state, double *unused, double *out_1796969033212122834) {
   out_1796969033212122834[0] = 0;
   out_1796969033212122834[1] = 0;
   out_1796969033212122834[2] = 0;
   out_1796969033212122834[3] = 0;
   out_1796969033212122834[4] = 0;
   out_1796969033212122834[5] = 0;
   out_1796969033212122834[6] = 1;
   out_1796969033212122834[7] = 0;
   out_1796969033212122834[8] = 0;
   out_1796969033212122834[9] = 0;
   out_1796969033212122834[10] = 0;
   out_1796969033212122834[11] = 0;
   out_1796969033212122834[12] = 0;
   out_1796969033212122834[13] = 0;
   out_1796969033212122834[14] = 0;
   out_1796969033212122834[15] = 0;
   out_1796969033212122834[16] = 0;
   out_1796969033212122834[17] = 0;
   out_1796969033212122834[18] = 0;
   out_1796969033212122834[19] = 0;
   out_1796969033212122834[20] = 0;
   out_1796969033212122834[21] = 0;
   out_1796969033212122834[22] = 0;
   out_1796969033212122834[23] = 0;
   out_1796969033212122834[24] = 0;
   out_1796969033212122834[25] = 1;
   out_1796969033212122834[26] = 0;
   out_1796969033212122834[27] = 0;
   out_1796969033212122834[28] = 0;
   out_1796969033212122834[29] = 0;
   out_1796969033212122834[30] = 0;
   out_1796969033212122834[31] = 0;
   out_1796969033212122834[32] = 0;
   out_1796969033212122834[33] = 0;
   out_1796969033212122834[34] = 0;
   out_1796969033212122834[35] = 0;
   out_1796969033212122834[36] = 0;
   out_1796969033212122834[37] = 0;
   out_1796969033212122834[38] = 0;
   out_1796969033212122834[39] = 0;
   out_1796969033212122834[40] = 0;
   out_1796969033212122834[41] = 0;
   out_1796969033212122834[42] = 0;
   out_1796969033212122834[43] = 0;
   out_1796969033212122834[44] = 1;
   out_1796969033212122834[45] = 0;
   out_1796969033212122834[46] = 0;
   out_1796969033212122834[47] = 0;
   out_1796969033212122834[48] = 0;
   out_1796969033212122834[49] = 0;
   out_1796969033212122834[50] = 0;
   out_1796969033212122834[51] = 0;
   out_1796969033212122834[52] = 0;
   out_1796969033212122834[53] = 0;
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
void pose_err_fun(double *nom_x, double *delta_x, double *out_9216583109696954003) {
  err_fun(nom_x, delta_x, out_9216583109696954003);
}
void pose_inv_err_fun(double *nom_x, double *true_x, double *out_2167481693381500202) {
  inv_err_fun(nom_x, true_x, out_2167481693381500202);
}
void pose_H_mod_fun(double *state, double *out_4437735939813000897) {
  H_mod_fun(state, out_4437735939813000897);
}
void pose_f_fun(double *state, double dt, double *out_3957796462437729436) {
  f_fun(state,  dt, out_3957796462437729436);
}
void pose_F_fun(double *state, double dt, double *out_6973067996849647153) {
  F_fun(state,  dt, out_6973067996849647153);
}
void pose_h_4(double *state, double *unused, double *out_1023334201191299959) {
  h_4(state, unused, out_1023334201191299959);
}
void pose_H_4(double *state, double *unused, double *out_5760209889551607363) {
  H_4(state, unused, out_5760209889551607363);
}
void pose_h_10(double *state, double *unused, double *out_2504184705434952103) {
  h_10(state, unused, out_2504184705434952103);
}
void pose_H_10(double *state, double *unused, double *out_3351750341368488463) {
  H_10(state, unused, out_3351750341368488463);
}
void pose_h_13(double *state, double *unused, double *out_7122033934026262260) {
  h_13(state, unused, out_7122033934026262260);
}
void pose_H_13(double *state, double *unused, double *out_2547936064219274562) {
  H_13(state, unused, out_2547936064219274562);
}
void pose_h_14(double *state, double *unused, double *out_3190443872996089872) {
  h_14(state, unused, out_3190443872996089872);
}
void pose_H_14(double *state, double *unused, double *out_1796969033212122834) {
  H_14(state, unused, out_1796969033212122834);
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

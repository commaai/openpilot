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
void err_fun(double *nom_x, double *delta_x, double *out_2237119375460706393) {
   out_2237119375460706393[0] = delta_x[0] + nom_x[0];
   out_2237119375460706393[1] = delta_x[1] + nom_x[1];
   out_2237119375460706393[2] = delta_x[2] + nom_x[2];
   out_2237119375460706393[3] = delta_x[3] + nom_x[3];
   out_2237119375460706393[4] = delta_x[4] + nom_x[4];
   out_2237119375460706393[5] = delta_x[5] + nom_x[5];
   out_2237119375460706393[6] = delta_x[6] + nom_x[6];
   out_2237119375460706393[7] = delta_x[7] + nom_x[7];
   out_2237119375460706393[8] = delta_x[8] + nom_x[8];
   out_2237119375460706393[9] = delta_x[9] + nom_x[9];
   out_2237119375460706393[10] = delta_x[10] + nom_x[10];
   out_2237119375460706393[11] = delta_x[11] + nom_x[11];
   out_2237119375460706393[12] = delta_x[12] + nom_x[12];
   out_2237119375460706393[13] = delta_x[13] + nom_x[13];
   out_2237119375460706393[14] = delta_x[14] + nom_x[14];
   out_2237119375460706393[15] = delta_x[15] + nom_x[15];
   out_2237119375460706393[16] = delta_x[16] + nom_x[16];
   out_2237119375460706393[17] = delta_x[17] + nom_x[17];
}
void inv_err_fun(double *nom_x, double *true_x, double *out_1180781287393608999) {
   out_1180781287393608999[0] = -nom_x[0] + true_x[0];
   out_1180781287393608999[1] = -nom_x[1] + true_x[1];
   out_1180781287393608999[2] = -nom_x[2] + true_x[2];
   out_1180781287393608999[3] = -nom_x[3] + true_x[3];
   out_1180781287393608999[4] = -nom_x[4] + true_x[4];
   out_1180781287393608999[5] = -nom_x[5] + true_x[5];
   out_1180781287393608999[6] = -nom_x[6] + true_x[6];
   out_1180781287393608999[7] = -nom_x[7] + true_x[7];
   out_1180781287393608999[8] = -nom_x[8] + true_x[8];
   out_1180781287393608999[9] = -nom_x[9] + true_x[9];
   out_1180781287393608999[10] = -nom_x[10] + true_x[10];
   out_1180781287393608999[11] = -nom_x[11] + true_x[11];
   out_1180781287393608999[12] = -nom_x[12] + true_x[12];
   out_1180781287393608999[13] = -nom_x[13] + true_x[13];
   out_1180781287393608999[14] = -nom_x[14] + true_x[14];
   out_1180781287393608999[15] = -nom_x[15] + true_x[15];
   out_1180781287393608999[16] = -nom_x[16] + true_x[16];
   out_1180781287393608999[17] = -nom_x[17] + true_x[17];
}
void H_mod_fun(double *state, double *out_1227232014655162702) {
   out_1227232014655162702[0] = 1.0;
   out_1227232014655162702[1] = 0.0;
   out_1227232014655162702[2] = 0.0;
   out_1227232014655162702[3] = 0.0;
   out_1227232014655162702[4] = 0.0;
   out_1227232014655162702[5] = 0.0;
   out_1227232014655162702[6] = 0.0;
   out_1227232014655162702[7] = 0.0;
   out_1227232014655162702[8] = 0.0;
   out_1227232014655162702[9] = 0.0;
   out_1227232014655162702[10] = 0.0;
   out_1227232014655162702[11] = 0.0;
   out_1227232014655162702[12] = 0.0;
   out_1227232014655162702[13] = 0.0;
   out_1227232014655162702[14] = 0.0;
   out_1227232014655162702[15] = 0.0;
   out_1227232014655162702[16] = 0.0;
   out_1227232014655162702[17] = 0.0;
   out_1227232014655162702[18] = 0.0;
   out_1227232014655162702[19] = 1.0;
   out_1227232014655162702[20] = 0.0;
   out_1227232014655162702[21] = 0.0;
   out_1227232014655162702[22] = 0.0;
   out_1227232014655162702[23] = 0.0;
   out_1227232014655162702[24] = 0.0;
   out_1227232014655162702[25] = 0.0;
   out_1227232014655162702[26] = 0.0;
   out_1227232014655162702[27] = 0.0;
   out_1227232014655162702[28] = 0.0;
   out_1227232014655162702[29] = 0.0;
   out_1227232014655162702[30] = 0.0;
   out_1227232014655162702[31] = 0.0;
   out_1227232014655162702[32] = 0.0;
   out_1227232014655162702[33] = 0.0;
   out_1227232014655162702[34] = 0.0;
   out_1227232014655162702[35] = 0.0;
   out_1227232014655162702[36] = 0.0;
   out_1227232014655162702[37] = 0.0;
   out_1227232014655162702[38] = 1.0;
   out_1227232014655162702[39] = 0.0;
   out_1227232014655162702[40] = 0.0;
   out_1227232014655162702[41] = 0.0;
   out_1227232014655162702[42] = 0.0;
   out_1227232014655162702[43] = 0.0;
   out_1227232014655162702[44] = 0.0;
   out_1227232014655162702[45] = 0.0;
   out_1227232014655162702[46] = 0.0;
   out_1227232014655162702[47] = 0.0;
   out_1227232014655162702[48] = 0.0;
   out_1227232014655162702[49] = 0.0;
   out_1227232014655162702[50] = 0.0;
   out_1227232014655162702[51] = 0.0;
   out_1227232014655162702[52] = 0.0;
   out_1227232014655162702[53] = 0.0;
   out_1227232014655162702[54] = 0.0;
   out_1227232014655162702[55] = 0.0;
   out_1227232014655162702[56] = 0.0;
   out_1227232014655162702[57] = 1.0;
   out_1227232014655162702[58] = 0.0;
   out_1227232014655162702[59] = 0.0;
   out_1227232014655162702[60] = 0.0;
   out_1227232014655162702[61] = 0.0;
   out_1227232014655162702[62] = 0.0;
   out_1227232014655162702[63] = 0.0;
   out_1227232014655162702[64] = 0.0;
   out_1227232014655162702[65] = 0.0;
   out_1227232014655162702[66] = 0.0;
   out_1227232014655162702[67] = 0.0;
   out_1227232014655162702[68] = 0.0;
   out_1227232014655162702[69] = 0.0;
   out_1227232014655162702[70] = 0.0;
   out_1227232014655162702[71] = 0.0;
   out_1227232014655162702[72] = 0.0;
   out_1227232014655162702[73] = 0.0;
   out_1227232014655162702[74] = 0.0;
   out_1227232014655162702[75] = 0.0;
   out_1227232014655162702[76] = 1.0;
   out_1227232014655162702[77] = 0.0;
   out_1227232014655162702[78] = 0.0;
   out_1227232014655162702[79] = 0.0;
   out_1227232014655162702[80] = 0.0;
   out_1227232014655162702[81] = 0.0;
   out_1227232014655162702[82] = 0.0;
   out_1227232014655162702[83] = 0.0;
   out_1227232014655162702[84] = 0.0;
   out_1227232014655162702[85] = 0.0;
   out_1227232014655162702[86] = 0.0;
   out_1227232014655162702[87] = 0.0;
   out_1227232014655162702[88] = 0.0;
   out_1227232014655162702[89] = 0.0;
   out_1227232014655162702[90] = 0.0;
   out_1227232014655162702[91] = 0.0;
   out_1227232014655162702[92] = 0.0;
   out_1227232014655162702[93] = 0.0;
   out_1227232014655162702[94] = 0.0;
   out_1227232014655162702[95] = 1.0;
   out_1227232014655162702[96] = 0.0;
   out_1227232014655162702[97] = 0.0;
   out_1227232014655162702[98] = 0.0;
   out_1227232014655162702[99] = 0.0;
   out_1227232014655162702[100] = 0.0;
   out_1227232014655162702[101] = 0.0;
   out_1227232014655162702[102] = 0.0;
   out_1227232014655162702[103] = 0.0;
   out_1227232014655162702[104] = 0.0;
   out_1227232014655162702[105] = 0.0;
   out_1227232014655162702[106] = 0.0;
   out_1227232014655162702[107] = 0.0;
   out_1227232014655162702[108] = 0.0;
   out_1227232014655162702[109] = 0.0;
   out_1227232014655162702[110] = 0.0;
   out_1227232014655162702[111] = 0.0;
   out_1227232014655162702[112] = 0.0;
   out_1227232014655162702[113] = 0.0;
   out_1227232014655162702[114] = 1.0;
   out_1227232014655162702[115] = 0.0;
   out_1227232014655162702[116] = 0.0;
   out_1227232014655162702[117] = 0.0;
   out_1227232014655162702[118] = 0.0;
   out_1227232014655162702[119] = 0.0;
   out_1227232014655162702[120] = 0.0;
   out_1227232014655162702[121] = 0.0;
   out_1227232014655162702[122] = 0.0;
   out_1227232014655162702[123] = 0.0;
   out_1227232014655162702[124] = 0.0;
   out_1227232014655162702[125] = 0.0;
   out_1227232014655162702[126] = 0.0;
   out_1227232014655162702[127] = 0.0;
   out_1227232014655162702[128] = 0.0;
   out_1227232014655162702[129] = 0.0;
   out_1227232014655162702[130] = 0.0;
   out_1227232014655162702[131] = 0.0;
   out_1227232014655162702[132] = 0.0;
   out_1227232014655162702[133] = 1.0;
   out_1227232014655162702[134] = 0.0;
   out_1227232014655162702[135] = 0.0;
   out_1227232014655162702[136] = 0.0;
   out_1227232014655162702[137] = 0.0;
   out_1227232014655162702[138] = 0.0;
   out_1227232014655162702[139] = 0.0;
   out_1227232014655162702[140] = 0.0;
   out_1227232014655162702[141] = 0.0;
   out_1227232014655162702[142] = 0.0;
   out_1227232014655162702[143] = 0.0;
   out_1227232014655162702[144] = 0.0;
   out_1227232014655162702[145] = 0.0;
   out_1227232014655162702[146] = 0.0;
   out_1227232014655162702[147] = 0.0;
   out_1227232014655162702[148] = 0.0;
   out_1227232014655162702[149] = 0.0;
   out_1227232014655162702[150] = 0.0;
   out_1227232014655162702[151] = 0.0;
   out_1227232014655162702[152] = 1.0;
   out_1227232014655162702[153] = 0.0;
   out_1227232014655162702[154] = 0.0;
   out_1227232014655162702[155] = 0.0;
   out_1227232014655162702[156] = 0.0;
   out_1227232014655162702[157] = 0.0;
   out_1227232014655162702[158] = 0.0;
   out_1227232014655162702[159] = 0.0;
   out_1227232014655162702[160] = 0.0;
   out_1227232014655162702[161] = 0.0;
   out_1227232014655162702[162] = 0.0;
   out_1227232014655162702[163] = 0.0;
   out_1227232014655162702[164] = 0.0;
   out_1227232014655162702[165] = 0.0;
   out_1227232014655162702[166] = 0.0;
   out_1227232014655162702[167] = 0.0;
   out_1227232014655162702[168] = 0.0;
   out_1227232014655162702[169] = 0.0;
   out_1227232014655162702[170] = 0.0;
   out_1227232014655162702[171] = 1.0;
   out_1227232014655162702[172] = 0.0;
   out_1227232014655162702[173] = 0.0;
   out_1227232014655162702[174] = 0.0;
   out_1227232014655162702[175] = 0.0;
   out_1227232014655162702[176] = 0.0;
   out_1227232014655162702[177] = 0.0;
   out_1227232014655162702[178] = 0.0;
   out_1227232014655162702[179] = 0.0;
   out_1227232014655162702[180] = 0.0;
   out_1227232014655162702[181] = 0.0;
   out_1227232014655162702[182] = 0.0;
   out_1227232014655162702[183] = 0.0;
   out_1227232014655162702[184] = 0.0;
   out_1227232014655162702[185] = 0.0;
   out_1227232014655162702[186] = 0.0;
   out_1227232014655162702[187] = 0.0;
   out_1227232014655162702[188] = 0.0;
   out_1227232014655162702[189] = 0.0;
   out_1227232014655162702[190] = 1.0;
   out_1227232014655162702[191] = 0.0;
   out_1227232014655162702[192] = 0.0;
   out_1227232014655162702[193] = 0.0;
   out_1227232014655162702[194] = 0.0;
   out_1227232014655162702[195] = 0.0;
   out_1227232014655162702[196] = 0.0;
   out_1227232014655162702[197] = 0.0;
   out_1227232014655162702[198] = 0.0;
   out_1227232014655162702[199] = 0.0;
   out_1227232014655162702[200] = 0.0;
   out_1227232014655162702[201] = 0.0;
   out_1227232014655162702[202] = 0.0;
   out_1227232014655162702[203] = 0.0;
   out_1227232014655162702[204] = 0.0;
   out_1227232014655162702[205] = 0.0;
   out_1227232014655162702[206] = 0.0;
   out_1227232014655162702[207] = 0.0;
   out_1227232014655162702[208] = 0.0;
   out_1227232014655162702[209] = 1.0;
   out_1227232014655162702[210] = 0.0;
   out_1227232014655162702[211] = 0.0;
   out_1227232014655162702[212] = 0.0;
   out_1227232014655162702[213] = 0.0;
   out_1227232014655162702[214] = 0.0;
   out_1227232014655162702[215] = 0.0;
   out_1227232014655162702[216] = 0.0;
   out_1227232014655162702[217] = 0.0;
   out_1227232014655162702[218] = 0.0;
   out_1227232014655162702[219] = 0.0;
   out_1227232014655162702[220] = 0.0;
   out_1227232014655162702[221] = 0.0;
   out_1227232014655162702[222] = 0.0;
   out_1227232014655162702[223] = 0.0;
   out_1227232014655162702[224] = 0.0;
   out_1227232014655162702[225] = 0.0;
   out_1227232014655162702[226] = 0.0;
   out_1227232014655162702[227] = 0.0;
   out_1227232014655162702[228] = 1.0;
   out_1227232014655162702[229] = 0.0;
   out_1227232014655162702[230] = 0.0;
   out_1227232014655162702[231] = 0.0;
   out_1227232014655162702[232] = 0.0;
   out_1227232014655162702[233] = 0.0;
   out_1227232014655162702[234] = 0.0;
   out_1227232014655162702[235] = 0.0;
   out_1227232014655162702[236] = 0.0;
   out_1227232014655162702[237] = 0.0;
   out_1227232014655162702[238] = 0.0;
   out_1227232014655162702[239] = 0.0;
   out_1227232014655162702[240] = 0.0;
   out_1227232014655162702[241] = 0.0;
   out_1227232014655162702[242] = 0.0;
   out_1227232014655162702[243] = 0.0;
   out_1227232014655162702[244] = 0.0;
   out_1227232014655162702[245] = 0.0;
   out_1227232014655162702[246] = 0.0;
   out_1227232014655162702[247] = 1.0;
   out_1227232014655162702[248] = 0.0;
   out_1227232014655162702[249] = 0.0;
   out_1227232014655162702[250] = 0.0;
   out_1227232014655162702[251] = 0.0;
   out_1227232014655162702[252] = 0.0;
   out_1227232014655162702[253] = 0.0;
   out_1227232014655162702[254] = 0.0;
   out_1227232014655162702[255] = 0.0;
   out_1227232014655162702[256] = 0.0;
   out_1227232014655162702[257] = 0.0;
   out_1227232014655162702[258] = 0.0;
   out_1227232014655162702[259] = 0.0;
   out_1227232014655162702[260] = 0.0;
   out_1227232014655162702[261] = 0.0;
   out_1227232014655162702[262] = 0.0;
   out_1227232014655162702[263] = 0.0;
   out_1227232014655162702[264] = 0.0;
   out_1227232014655162702[265] = 0.0;
   out_1227232014655162702[266] = 1.0;
   out_1227232014655162702[267] = 0.0;
   out_1227232014655162702[268] = 0.0;
   out_1227232014655162702[269] = 0.0;
   out_1227232014655162702[270] = 0.0;
   out_1227232014655162702[271] = 0.0;
   out_1227232014655162702[272] = 0.0;
   out_1227232014655162702[273] = 0.0;
   out_1227232014655162702[274] = 0.0;
   out_1227232014655162702[275] = 0.0;
   out_1227232014655162702[276] = 0.0;
   out_1227232014655162702[277] = 0.0;
   out_1227232014655162702[278] = 0.0;
   out_1227232014655162702[279] = 0.0;
   out_1227232014655162702[280] = 0.0;
   out_1227232014655162702[281] = 0.0;
   out_1227232014655162702[282] = 0.0;
   out_1227232014655162702[283] = 0.0;
   out_1227232014655162702[284] = 0.0;
   out_1227232014655162702[285] = 1.0;
   out_1227232014655162702[286] = 0.0;
   out_1227232014655162702[287] = 0.0;
   out_1227232014655162702[288] = 0.0;
   out_1227232014655162702[289] = 0.0;
   out_1227232014655162702[290] = 0.0;
   out_1227232014655162702[291] = 0.0;
   out_1227232014655162702[292] = 0.0;
   out_1227232014655162702[293] = 0.0;
   out_1227232014655162702[294] = 0.0;
   out_1227232014655162702[295] = 0.0;
   out_1227232014655162702[296] = 0.0;
   out_1227232014655162702[297] = 0.0;
   out_1227232014655162702[298] = 0.0;
   out_1227232014655162702[299] = 0.0;
   out_1227232014655162702[300] = 0.0;
   out_1227232014655162702[301] = 0.0;
   out_1227232014655162702[302] = 0.0;
   out_1227232014655162702[303] = 0.0;
   out_1227232014655162702[304] = 1.0;
   out_1227232014655162702[305] = 0.0;
   out_1227232014655162702[306] = 0.0;
   out_1227232014655162702[307] = 0.0;
   out_1227232014655162702[308] = 0.0;
   out_1227232014655162702[309] = 0.0;
   out_1227232014655162702[310] = 0.0;
   out_1227232014655162702[311] = 0.0;
   out_1227232014655162702[312] = 0.0;
   out_1227232014655162702[313] = 0.0;
   out_1227232014655162702[314] = 0.0;
   out_1227232014655162702[315] = 0.0;
   out_1227232014655162702[316] = 0.0;
   out_1227232014655162702[317] = 0.0;
   out_1227232014655162702[318] = 0.0;
   out_1227232014655162702[319] = 0.0;
   out_1227232014655162702[320] = 0.0;
   out_1227232014655162702[321] = 0.0;
   out_1227232014655162702[322] = 0.0;
   out_1227232014655162702[323] = 1.0;
}
void f_fun(double *state, double dt, double *out_5292339542472629360) {
   out_5292339542472629360[0] = atan2((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), -(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]));
   out_5292339542472629360[1] = asin(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]));
   out_5292339542472629360[2] = atan2(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), -(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]));
   out_5292339542472629360[3] = dt*state[12] + state[3];
   out_5292339542472629360[4] = dt*state[13] + state[4];
   out_5292339542472629360[5] = dt*state[14] + state[5];
   out_5292339542472629360[6] = state[6];
   out_5292339542472629360[7] = state[7];
   out_5292339542472629360[8] = state[8];
   out_5292339542472629360[9] = state[9];
   out_5292339542472629360[10] = state[10];
   out_5292339542472629360[11] = state[11];
   out_5292339542472629360[12] = state[12];
   out_5292339542472629360[13] = state[13];
   out_5292339542472629360[14] = state[14];
   out_5292339542472629360[15] = state[15];
   out_5292339542472629360[16] = state[16];
   out_5292339542472629360[17] = state[17];
}
void F_fun(double *state, double dt, double *out_8687253702951226026) {
   out_8687253702951226026[0] = ((-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*cos(state[0])*cos(state[1]) - sin(state[0])*cos(dt*state[6])*cos(dt*state[7])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + ((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*cos(state[0])*cos(state[1]) - sin(dt*state[6])*sin(state[0])*cos(dt*state[7])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_8687253702951226026[1] = ((-sin(dt*state[6])*sin(dt*state[8]) - sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*cos(state[1]) - (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*sin(state[1]) - sin(state[1])*cos(dt*state[6])*cos(dt*state[7])*cos(state[0]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*sin(state[1]) + (-sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) + sin(dt*state[8])*cos(dt*state[6]))*cos(state[1]) - sin(dt*state[6])*sin(state[1])*cos(dt*state[7])*cos(state[0]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_8687253702951226026[2] = 0;
   out_8687253702951226026[3] = 0;
   out_8687253702951226026[4] = 0;
   out_8687253702951226026[5] = 0;
   out_8687253702951226026[6] = (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(dt*cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*sin(dt*state[8]) - dt*sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-dt*sin(dt*state[6])*cos(dt*state[8]) + dt*sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) - dt*cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (dt*sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_8687253702951226026[7] = (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[6])*sin(dt*state[7])*cos(state[0])*cos(state[1]) + dt*sin(dt*state[6])*sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) - dt*sin(dt*state[6])*sin(state[1])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[7])*cos(dt*state[6])*cos(state[0])*cos(state[1]) + dt*sin(dt*state[8])*sin(state[0])*cos(dt*state[6])*cos(dt*state[7])*cos(state[1]) - dt*sin(state[1])*cos(dt*state[6])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_8687253702951226026[8] = ((dt*sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + dt*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (dt*sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + ((dt*sin(dt*state[6])*sin(dt*state[8]) + dt*sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*cos(dt*state[8]) + dt*sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_8687253702951226026[9] = 0;
   out_8687253702951226026[10] = 0;
   out_8687253702951226026[11] = 0;
   out_8687253702951226026[12] = 0;
   out_8687253702951226026[13] = 0;
   out_8687253702951226026[14] = 0;
   out_8687253702951226026[15] = 0;
   out_8687253702951226026[16] = 0;
   out_8687253702951226026[17] = 0;
   out_8687253702951226026[18] = (-sin(dt*state[7])*sin(state[0])*cos(state[1]) - sin(dt*state[8])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_8687253702951226026[19] = (-sin(dt*state[7])*sin(state[1])*cos(state[0]) + sin(dt*state[8])*sin(state[0])*sin(state[1])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_8687253702951226026[20] = 0;
   out_8687253702951226026[21] = 0;
   out_8687253702951226026[22] = 0;
   out_8687253702951226026[23] = 0;
   out_8687253702951226026[24] = 0;
   out_8687253702951226026[25] = (dt*sin(dt*state[7])*sin(dt*state[8])*sin(state[0])*cos(state[1]) - dt*sin(dt*state[7])*sin(state[1])*cos(dt*state[8]) + dt*cos(dt*state[7])*cos(state[0])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_8687253702951226026[26] = (-dt*sin(dt*state[8])*sin(state[1])*cos(dt*state[7]) - dt*sin(state[0])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_8687253702951226026[27] = 0;
   out_8687253702951226026[28] = 0;
   out_8687253702951226026[29] = 0;
   out_8687253702951226026[30] = 0;
   out_8687253702951226026[31] = 0;
   out_8687253702951226026[32] = 0;
   out_8687253702951226026[33] = 0;
   out_8687253702951226026[34] = 0;
   out_8687253702951226026[35] = 0;
   out_8687253702951226026[36] = ((sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[7]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[7]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_8687253702951226026[37] = (-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(-sin(dt*state[7])*sin(state[2])*cos(state[0])*cos(state[1]) + sin(dt*state[8])*sin(state[0])*sin(state[2])*cos(dt*state[7])*cos(state[1]) - sin(state[1])*sin(state[2])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*(-sin(dt*state[7])*cos(state[0])*cos(state[1])*cos(state[2]) + sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1])*cos(state[2]) - sin(state[1])*cos(dt*state[7])*cos(dt*state[8])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_8687253702951226026[38] = ((-sin(state[0])*sin(state[2]) - sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (-sin(state[0])*sin(state[1])*sin(state[2]) - cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_8687253702951226026[39] = 0;
   out_8687253702951226026[40] = 0;
   out_8687253702951226026[41] = 0;
   out_8687253702951226026[42] = 0;
   out_8687253702951226026[43] = (-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(dt*(sin(state[0])*cos(state[2]) - sin(state[1])*sin(state[2])*cos(state[0]))*cos(dt*state[7]) - dt*(sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[7])*sin(dt*state[8]) - dt*sin(dt*state[7])*sin(state[2])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*(dt*(-sin(state[0])*sin(state[2]) - sin(state[1])*cos(state[0])*cos(state[2]))*cos(dt*state[7]) - dt*(sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[7])*sin(dt*state[8]) - dt*sin(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_8687253702951226026[44] = (dt*(sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*cos(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*sin(state[2])*cos(dt*state[7])*cos(state[1]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + (dt*(sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*cos(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[7])*cos(state[1])*cos(state[2]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_8687253702951226026[45] = 0;
   out_8687253702951226026[46] = 0;
   out_8687253702951226026[47] = 0;
   out_8687253702951226026[48] = 0;
   out_8687253702951226026[49] = 0;
   out_8687253702951226026[50] = 0;
   out_8687253702951226026[51] = 0;
   out_8687253702951226026[52] = 0;
   out_8687253702951226026[53] = 0;
   out_8687253702951226026[54] = 0;
   out_8687253702951226026[55] = 0;
   out_8687253702951226026[56] = 0;
   out_8687253702951226026[57] = 1;
   out_8687253702951226026[58] = 0;
   out_8687253702951226026[59] = 0;
   out_8687253702951226026[60] = 0;
   out_8687253702951226026[61] = 0;
   out_8687253702951226026[62] = 0;
   out_8687253702951226026[63] = 0;
   out_8687253702951226026[64] = 0;
   out_8687253702951226026[65] = 0;
   out_8687253702951226026[66] = dt;
   out_8687253702951226026[67] = 0;
   out_8687253702951226026[68] = 0;
   out_8687253702951226026[69] = 0;
   out_8687253702951226026[70] = 0;
   out_8687253702951226026[71] = 0;
   out_8687253702951226026[72] = 0;
   out_8687253702951226026[73] = 0;
   out_8687253702951226026[74] = 0;
   out_8687253702951226026[75] = 0;
   out_8687253702951226026[76] = 1;
   out_8687253702951226026[77] = 0;
   out_8687253702951226026[78] = 0;
   out_8687253702951226026[79] = 0;
   out_8687253702951226026[80] = 0;
   out_8687253702951226026[81] = 0;
   out_8687253702951226026[82] = 0;
   out_8687253702951226026[83] = 0;
   out_8687253702951226026[84] = 0;
   out_8687253702951226026[85] = dt;
   out_8687253702951226026[86] = 0;
   out_8687253702951226026[87] = 0;
   out_8687253702951226026[88] = 0;
   out_8687253702951226026[89] = 0;
   out_8687253702951226026[90] = 0;
   out_8687253702951226026[91] = 0;
   out_8687253702951226026[92] = 0;
   out_8687253702951226026[93] = 0;
   out_8687253702951226026[94] = 0;
   out_8687253702951226026[95] = 1;
   out_8687253702951226026[96] = 0;
   out_8687253702951226026[97] = 0;
   out_8687253702951226026[98] = 0;
   out_8687253702951226026[99] = 0;
   out_8687253702951226026[100] = 0;
   out_8687253702951226026[101] = 0;
   out_8687253702951226026[102] = 0;
   out_8687253702951226026[103] = 0;
   out_8687253702951226026[104] = dt;
   out_8687253702951226026[105] = 0;
   out_8687253702951226026[106] = 0;
   out_8687253702951226026[107] = 0;
   out_8687253702951226026[108] = 0;
   out_8687253702951226026[109] = 0;
   out_8687253702951226026[110] = 0;
   out_8687253702951226026[111] = 0;
   out_8687253702951226026[112] = 0;
   out_8687253702951226026[113] = 0;
   out_8687253702951226026[114] = 1;
   out_8687253702951226026[115] = 0;
   out_8687253702951226026[116] = 0;
   out_8687253702951226026[117] = 0;
   out_8687253702951226026[118] = 0;
   out_8687253702951226026[119] = 0;
   out_8687253702951226026[120] = 0;
   out_8687253702951226026[121] = 0;
   out_8687253702951226026[122] = 0;
   out_8687253702951226026[123] = 0;
   out_8687253702951226026[124] = 0;
   out_8687253702951226026[125] = 0;
   out_8687253702951226026[126] = 0;
   out_8687253702951226026[127] = 0;
   out_8687253702951226026[128] = 0;
   out_8687253702951226026[129] = 0;
   out_8687253702951226026[130] = 0;
   out_8687253702951226026[131] = 0;
   out_8687253702951226026[132] = 0;
   out_8687253702951226026[133] = 1;
   out_8687253702951226026[134] = 0;
   out_8687253702951226026[135] = 0;
   out_8687253702951226026[136] = 0;
   out_8687253702951226026[137] = 0;
   out_8687253702951226026[138] = 0;
   out_8687253702951226026[139] = 0;
   out_8687253702951226026[140] = 0;
   out_8687253702951226026[141] = 0;
   out_8687253702951226026[142] = 0;
   out_8687253702951226026[143] = 0;
   out_8687253702951226026[144] = 0;
   out_8687253702951226026[145] = 0;
   out_8687253702951226026[146] = 0;
   out_8687253702951226026[147] = 0;
   out_8687253702951226026[148] = 0;
   out_8687253702951226026[149] = 0;
   out_8687253702951226026[150] = 0;
   out_8687253702951226026[151] = 0;
   out_8687253702951226026[152] = 1;
   out_8687253702951226026[153] = 0;
   out_8687253702951226026[154] = 0;
   out_8687253702951226026[155] = 0;
   out_8687253702951226026[156] = 0;
   out_8687253702951226026[157] = 0;
   out_8687253702951226026[158] = 0;
   out_8687253702951226026[159] = 0;
   out_8687253702951226026[160] = 0;
   out_8687253702951226026[161] = 0;
   out_8687253702951226026[162] = 0;
   out_8687253702951226026[163] = 0;
   out_8687253702951226026[164] = 0;
   out_8687253702951226026[165] = 0;
   out_8687253702951226026[166] = 0;
   out_8687253702951226026[167] = 0;
   out_8687253702951226026[168] = 0;
   out_8687253702951226026[169] = 0;
   out_8687253702951226026[170] = 0;
   out_8687253702951226026[171] = 1;
   out_8687253702951226026[172] = 0;
   out_8687253702951226026[173] = 0;
   out_8687253702951226026[174] = 0;
   out_8687253702951226026[175] = 0;
   out_8687253702951226026[176] = 0;
   out_8687253702951226026[177] = 0;
   out_8687253702951226026[178] = 0;
   out_8687253702951226026[179] = 0;
   out_8687253702951226026[180] = 0;
   out_8687253702951226026[181] = 0;
   out_8687253702951226026[182] = 0;
   out_8687253702951226026[183] = 0;
   out_8687253702951226026[184] = 0;
   out_8687253702951226026[185] = 0;
   out_8687253702951226026[186] = 0;
   out_8687253702951226026[187] = 0;
   out_8687253702951226026[188] = 0;
   out_8687253702951226026[189] = 0;
   out_8687253702951226026[190] = 1;
   out_8687253702951226026[191] = 0;
   out_8687253702951226026[192] = 0;
   out_8687253702951226026[193] = 0;
   out_8687253702951226026[194] = 0;
   out_8687253702951226026[195] = 0;
   out_8687253702951226026[196] = 0;
   out_8687253702951226026[197] = 0;
   out_8687253702951226026[198] = 0;
   out_8687253702951226026[199] = 0;
   out_8687253702951226026[200] = 0;
   out_8687253702951226026[201] = 0;
   out_8687253702951226026[202] = 0;
   out_8687253702951226026[203] = 0;
   out_8687253702951226026[204] = 0;
   out_8687253702951226026[205] = 0;
   out_8687253702951226026[206] = 0;
   out_8687253702951226026[207] = 0;
   out_8687253702951226026[208] = 0;
   out_8687253702951226026[209] = 1;
   out_8687253702951226026[210] = 0;
   out_8687253702951226026[211] = 0;
   out_8687253702951226026[212] = 0;
   out_8687253702951226026[213] = 0;
   out_8687253702951226026[214] = 0;
   out_8687253702951226026[215] = 0;
   out_8687253702951226026[216] = 0;
   out_8687253702951226026[217] = 0;
   out_8687253702951226026[218] = 0;
   out_8687253702951226026[219] = 0;
   out_8687253702951226026[220] = 0;
   out_8687253702951226026[221] = 0;
   out_8687253702951226026[222] = 0;
   out_8687253702951226026[223] = 0;
   out_8687253702951226026[224] = 0;
   out_8687253702951226026[225] = 0;
   out_8687253702951226026[226] = 0;
   out_8687253702951226026[227] = 0;
   out_8687253702951226026[228] = 1;
   out_8687253702951226026[229] = 0;
   out_8687253702951226026[230] = 0;
   out_8687253702951226026[231] = 0;
   out_8687253702951226026[232] = 0;
   out_8687253702951226026[233] = 0;
   out_8687253702951226026[234] = 0;
   out_8687253702951226026[235] = 0;
   out_8687253702951226026[236] = 0;
   out_8687253702951226026[237] = 0;
   out_8687253702951226026[238] = 0;
   out_8687253702951226026[239] = 0;
   out_8687253702951226026[240] = 0;
   out_8687253702951226026[241] = 0;
   out_8687253702951226026[242] = 0;
   out_8687253702951226026[243] = 0;
   out_8687253702951226026[244] = 0;
   out_8687253702951226026[245] = 0;
   out_8687253702951226026[246] = 0;
   out_8687253702951226026[247] = 1;
   out_8687253702951226026[248] = 0;
   out_8687253702951226026[249] = 0;
   out_8687253702951226026[250] = 0;
   out_8687253702951226026[251] = 0;
   out_8687253702951226026[252] = 0;
   out_8687253702951226026[253] = 0;
   out_8687253702951226026[254] = 0;
   out_8687253702951226026[255] = 0;
   out_8687253702951226026[256] = 0;
   out_8687253702951226026[257] = 0;
   out_8687253702951226026[258] = 0;
   out_8687253702951226026[259] = 0;
   out_8687253702951226026[260] = 0;
   out_8687253702951226026[261] = 0;
   out_8687253702951226026[262] = 0;
   out_8687253702951226026[263] = 0;
   out_8687253702951226026[264] = 0;
   out_8687253702951226026[265] = 0;
   out_8687253702951226026[266] = 1;
   out_8687253702951226026[267] = 0;
   out_8687253702951226026[268] = 0;
   out_8687253702951226026[269] = 0;
   out_8687253702951226026[270] = 0;
   out_8687253702951226026[271] = 0;
   out_8687253702951226026[272] = 0;
   out_8687253702951226026[273] = 0;
   out_8687253702951226026[274] = 0;
   out_8687253702951226026[275] = 0;
   out_8687253702951226026[276] = 0;
   out_8687253702951226026[277] = 0;
   out_8687253702951226026[278] = 0;
   out_8687253702951226026[279] = 0;
   out_8687253702951226026[280] = 0;
   out_8687253702951226026[281] = 0;
   out_8687253702951226026[282] = 0;
   out_8687253702951226026[283] = 0;
   out_8687253702951226026[284] = 0;
   out_8687253702951226026[285] = 1;
   out_8687253702951226026[286] = 0;
   out_8687253702951226026[287] = 0;
   out_8687253702951226026[288] = 0;
   out_8687253702951226026[289] = 0;
   out_8687253702951226026[290] = 0;
   out_8687253702951226026[291] = 0;
   out_8687253702951226026[292] = 0;
   out_8687253702951226026[293] = 0;
   out_8687253702951226026[294] = 0;
   out_8687253702951226026[295] = 0;
   out_8687253702951226026[296] = 0;
   out_8687253702951226026[297] = 0;
   out_8687253702951226026[298] = 0;
   out_8687253702951226026[299] = 0;
   out_8687253702951226026[300] = 0;
   out_8687253702951226026[301] = 0;
   out_8687253702951226026[302] = 0;
   out_8687253702951226026[303] = 0;
   out_8687253702951226026[304] = 1;
   out_8687253702951226026[305] = 0;
   out_8687253702951226026[306] = 0;
   out_8687253702951226026[307] = 0;
   out_8687253702951226026[308] = 0;
   out_8687253702951226026[309] = 0;
   out_8687253702951226026[310] = 0;
   out_8687253702951226026[311] = 0;
   out_8687253702951226026[312] = 0;
   out_8687253702951226026[313] = 0;
   out_8687253702951226026[314] = 0;
   out_8687253702951226026[315] = 0;
   out_8687253702951226026[316] = 0;
   out_8687253702951226026[317] = 0;
   out_8687253702951226026[318] = 0;
   out_8687253702951226026[319] = 0;
   out_8687253702951226026[320] = 0;
   out_8687253702951226026[321] = 0;
   out_8687253702951226026[322] = 0;
   out_8687253702951226026[323] = 1;
}
void h_4(double *state, double *unused, double *out_6840893137739860640) {
   out_6840893137739860640[0] = state[6] + state[9];
   out_6840893137739860640[1] = state[7] + state[10];
   out_6840893137739860640[2] = state[8] + state[11];
}
void H_4(double *state, double *unused, double *out_4999039224499070274) {
   out_4999039224499070274[0] = 0;
   out_4999039224499070274[1] = 0;
   out_4999039224499070274[2] = 0;
   out_4999039224499070274[3] = 0;
   out_4999039224499070274[4] = 0;
   out_4999039224499070274[5] = 0;
   out_4999039224499070274[6] = 1;
   out_4999039224499070274[7] = 0;
   out_4999039224499070274[8] = 0;
   out_4999039224499070274[9] = 1;
   out_4999039224499070274[10] = 0;
   out_4999039224499070274[11] = 0;
   out_4999039224499070274[12] = 0;
   out_4999039224499070274[13] = 0;
   out_4999039224499070274[14] = 0;
   out_4999039224499070274[15] = 0;
   out_4999039224499070274[16] = 0;
   out_4999039224499070274[17] = 0;
   out_4999039224499070274[18] = 0;
   out_4999039224499070274[19] = 0;
   out_4999039224499070274[20] = 0;
   out_4999039224499070274[21] = 0;
   out_4999039224499070274[22] = 0;
   out_4999039224499070274[23] = 0;
   out_4999039224499070274[24] = 0;
   out_4999039224499070274[25] = 1;
   out_4999039224499070274[26] = 0;
   out_4999039224499070274[27] = 0;
   out_4999039224499070274[28] = 1;
   out_4999039224499070274[29] = 0;
   out_4999039224499070274[30] = 0;
   out_4999039224499070274[31] = 0;
   out_4999039224499070274[32] = 0;
   out_4999039224499070274[33] = 0;
   out_4999039224499070274[34] = 0;
   out_4999039224499070274[35] = 0;
   out_4999039224499070274[36] = 0;
   out_4999039224499070274[37] = 0;
   out_4999039224499070274[38] = 0;
   out_4999039224499070274[39] = 0;
   out_4999039224499070274[40] = 0;
   out_4999039224499070274[41] = 0;
   out_4999039224499070274[42] = 0;
   out_4999039224499070274[43] = 0;
   out_4999039224499070274[44] = 1;
   out_4999039224499070274[45] = 0;
   out_4999039224499070274[46] = 0;
   out_4999039224499070274[47] = 1;
   out_4999039224499070274[48] = 0;
   out_4999039224499070274[49] = 0;
   out_4999039224499070274[50] = 0;
   out_4999039224499070274[51] = 0;
   out_4999039224499070274[52] = 0;
   out_4999039224499070274[53] = 0;
}
void h_10(double *state, double *unused, double *out_7332206109034398728) {
   out_7332206109034398728[0] = 9.8100000000000005*sin(state[1]) - state[4]*state[8] + state[5]*state[7] + state[12] + state[15];
   out_7332206109034398728[1] = -9.8100000000000005*sin(state[0])*cos(state[1]) + state[3]*state[8] - state[5]*state[6] + state[13] + state[16];
   out_7332206109034398728[2] = -9.8100000000000005*cos(state[0])*cos(state[1]) - state[3]*state[7] + state[4]*state[6] + state[14] + state[17];
}
void H_10(double *state, double *unused, double *out_7151450833202886347) {
   out_7151450833202886347[0] = 0;
   out_7151450833202886347[1] = 9.8100000000000005*cos(state[1]);
   out_7151450833202886347[2] = 0;
   out_7151450833202886347[3] = 0;
   out_7151450833202886347[4] = -state[8];
   out_7151450833202886347[5] = state[7];
   out_7151450833202886347[6] = 0;
   out_7151450833202886347[7] = state[5];
   out_7151450833202886347[8] = -state[4];
   out_7151450833202886347[9] = 0;
   out_7151450833202886347[10] = 0;
   out_7151450833202886347[11] = 0;
   out_7151450833202886347[12] = 1;
   out_7151450833202886347[13] = 0;
   out_7151450833202886347[14] = 0;
   out_7151450833202886347[15] = 1;
   out_7151450833202886347[16] = 0;
   out_7151450833202886347[17] = 0;
   out_7151450833202886347[18] = -9.8100000000000005*cos(state[0])*cos(state[1]);
   out_7151450833202886347[19] = 9.8100000000000005*sin(state[0])*sin(state[1]);
   out_7151450833202886347[20] = 0;
   out_7151450833202886347[21] = state[8];
   out_7151450833202886347[22] = 0;
   out_7151450833202886347[23] = -state[6];
   out_7151450833202886347[24] = -state[5];
   out_7151450833202886347[25] = 0;
   out_7151450833202886347[26] = state[3];
   out_7151450833202886347[27] = 0;
   out_7151450833202886347[28] = 0;
   out_7151450833202886347[29] = 0;
   out_7151450833202886347[30] = 0;
   out_7151450833202886347[31] = 1;
   out_7151450833202886347[32] = 0;
   out_7151450833202886347[33] = 0;
   out_7151450833202886347[34] = 1;
   out_7151450833202886347[35] = 0;
   out_7151450833202886347[36] = 9.8100000000000005*sin(state[0])*cos(state[1]);
   out_7151450833202886347[37] = 9.8100000000000005*sin(state[1])*cos(state[0]);
   out_7151450833202886347[38] = 0;
   out_7151450833202886347[39] = -state[7];
   out_7151450833202886347[40] = state[6];
   out_7151450833202886347[41] = 0;
   out_7151450833202886347[42] = state[4];
   out_7151450833202886347[43] = -state[3];
   out_7151450833202886347[44] = 0;
   out_7151450833202886347[45] = 0;
   out_7151450833202886347[46] = 0;
   out_7151450833202886347[47] = 0;
   out_7151450833202886347[48] = 0;
   out_7151450833202886347[49] = 0;
   out_7151450833202886347[50] = 1;
   out_7151450833202886347[51] = 0;
   out_7151450833202886347[52] = 0;
   out_7151450833202886347[53] = 1;
}
void h_13(double *state, double *unused, double *out_2172823720052126642) {
   out_2172823720052126642[0] = state[3];
   out_2172823720052126642[1] = state[4];
   out_2172823720052126642[2] = state[5];
}
void H_13(double *state, double *unused, double *out_8211313049831403075) {
   out_8211313049831403075[0] = 0;
   out_8211313049831403075[1] = 0;
   out_8211313049831403075[2] = 0;
   out_8211313049831403075[3] = 1;
   out_8211313049831403075[4] = 0;
   out_8211313049831403075[5] = 0;
   out_8211313049831403075[6] = 0;
   out_8211313049831403075[7] = 0;
   out_8211313049831403075[8] = 0;
   out_8211313049831403075[9] = 0;
   out_8211313049831403075[10] = 0;
   out_8211313049831403075[11] = 0;
   out_8211313049831403075[12] = 0;
   out_8211313049831403075[13] = 0;
   out_8211313049831403075[14] = 0;
   out_8211313049831403075[15] = 0;
   out_8211313049831403075[16] = 0;
   out_8211313049831403075[17] = 0;
   out_8211313049831403075[18] = 0;
   out_8211313049831403075[19] = 0;
   out_8211313049831403075[20] = 0;
   out_8211313049831403075[21] = 0;
   out_8211313049831403075[22] = 1;
   out_8211313049831403075[23] = 0;
   out_8211313049831403075[24] = 0;
   out_8211313049831403075[25] = 0;
   out_8211313049831403075[26] = 0;
   out_8211313049831403075[27] = 0;
   out_8211313049831403075[28] = 0;
   out_8211313049831403075[29] = 0;
   out_8211313049831403075[30] = 0;
   out_8211313049831403075[31] = 0;
   out_8211313049831403075[32] = 0;
   out_8211313049831403075[33] = 0;
   out_8211313049831403075[34] = 0;
   out_8211313049831403075[35] = 0;
   out_8211313049831403075[36] = 0;
   out_8211313049831403075[37] = 0;
   out_8211313049831403075[38] = 0;
   out_8211313049831403075[39] = 0;
   out_8211313049831403075[40] = 0;
   out_8211313049831403075[41] = 1;
   out_8211313049831403075[42] = 0;
   out_8211313049831403075[43] = 0;
   out_8211313049831403075[44] = 0;
   out_8211313049831403075[45] = 0;
   out_8211313049831403075[46] = 0;
   out_8211313049831403075[47] = 0;
   out_8211313049831403075[48] = 0;
   out_8211313049831403075[49] = 0;
   out_8211313049831403075[50] = 0;
   out_8211313049831403075[51] = 0;
   out_8211313049831403075[52] = 0;
   out_8211313049831403075[53] = 0;
}
void h_14(double *state, double *unused, double *out_3314977798998295347) {
   out_3314977798998295347[0] = state[6];
   out_3314977798998295347[1] = state[7];
   out_3314977798998295347[2] = state[8];
}
void H_14(double *state, double *unused, double *out_8962280080838554803) {
   out_8962280080838554803[0] = 0;
   out_8962280080838554803[1] = 0;
   out_8962280080838554803[2] = 0;
   out_8962280080838554803[3] = 0;
   out_8962280080838554803[4] = 0;
   out_8962280080838554803[5] = 0;
   out_8962280080838554803[6] = 1;
   out_8962280080838554803[7] = 0;
   out_8962280080838554803[8] = 0;
   out_8962280080838554803[9] = 0;
   out_8962280080838554803[10] = 0;
   out_8962280080838554803[11] = 0;
   out_8962280080838554803[12] = 0;
   out_8962280080838554803[13] = 0;
   out_8962280080838554803[14] = 0;
   out_8962280080838554803[15] = 0;
   out_8962280080838554803[16] = 0;
   out_8962280080838554803[17] = 0;
   out_8962280080838554803[18] = 0;
   out_8962280080838554803[19] = 0;
   out_8962280080838554803[20] = 0;
   out_8962280080838554803[21] = 0;
   out_8962280080838554803[22] = 0;
   out_8962280080838554803[23] = 0;
   out_8962280080838554803[24] = 0;
   out_8962280080838554803[25] = 1;
   out_8962280080838554803[26] = 0;
   out_8962280080838554803[27] = 0;
   out_8962280080838554803[28] = 0;
   out_8962280080838554803[29] = 0;
   out_8962280080838554803[30] = 0;
   out_8962280080838554803[31] = 0;
   out_8962280080838554803[32] = 0;
   out_8962280080838554803[33] = 0;
   out_8962280080838554803[34] = 0;
   out_8962280080838554803[35] = 0;
   out_8962280080838554803[36] = 0;
   out_8962280080838554803[37] = 0;
   out_8962280080838554803[38] = 0;
   out_8962280080838554803[39] = 0;
   out_8962280080838554803[40] = 0;
   out_8962280080838554803[41] = 0;
   out_8962280080838554803[42] = 0;
   out_8962280080838554803[43] = 0;
   out_8962280080838554803[44] = 1;
   out_8962280080838554803[45] = 0;
   out_8962280080838554803[46] = 0;
   out_8962280080838554803[47] = 0;
   out_8962280080838554803[48] = 0;
   out_8962280080838554803[49] = 0;
   out_8962280080838554803[50] = 0;
   out_8962280080838554803[51] = 0;
   out_8962280080838554803[52] = 0;
   out_8962280080838554803[53] = 0;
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
void pose_err_fun(double *nom_x, double *delta_x, double *out_2237119375460706393) {
  err_fun(nom_x, delta_x, out_2237119375460706393);
}
void pose_inv_err_fun(double *nom_x, double *true_x, double *out_1180781287393608999) {
  inv_err_fun(nom_x, true_x, out_1180781287393608999);
}
void pose_H_mod_fun(double *state, double *out_1227232014655162702) {
  H_mod_fun(state, out_1227232014655162702);
}
void pose_f_fun(double *state, double dt, double *out_5292339542472629360) {
  f_fun(state,  dt, out_5292339542472629360);
}
void pose_F_fun(double *state, double dt, double *out_8687253702951226026) {
  F_fun(state,  dt, out_8687253702951226026);
}
void pose_h_4(double *state, double *unused, double *out_6840893137739860640) {
  h_4(state, unused, out_6840893137739860640);
}
void pose_H_4(double *state, double *unused, double *out_4999039224499070274) {
  H_4(state, unused, out_4999039224499070274);
}
void pose_h_10(double *state, double *unused, double *out_7332206109034398728) {
  h_10(state, unused, out_7332206109034398728);
}
void pose_H_10(double *state, double *unused, double *out_7151450833202886347) {
  H_10(state, unused, out_7151450833202886347);
}
void pose_h_13(double *state, double *unused, double *out_2172823720052126642) {
  h_13(state, unused, out_2172823720052126642);
}
void pose_H_13(double *state, double *unused, double *out_8211313049831403075) {
  H_13(state, unused, out_8211313049831403075);
}
void pose_h_14(double *state, double *unused, double *out_3314977798998295347) {
  h_14(state, unused, out_3314977798998295347);
}
void pose_H_14(double *state, double *unused, double *out_8962280080838554803) {
  H_14(state, unused, out_8962280080838554803);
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

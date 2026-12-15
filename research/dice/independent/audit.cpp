// Independent full-history audit for the two-dice versus one-die benchmark.
// A strictly increasing bid sequence is represented by its set of bids.
#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif
#include <algorithm>
#include <cmath>
#include <vector>
using namespace std;
const int M = 262144;
int rd[21][2], dep[M], bid[M], par[M];
bool truth[19][21][6];
int init() {
  int k = 0;
  for (int x = 1; x < 7; x++)
    for (int y = x; y <= 6; y++) {
      rd[k][0] = x;
      rd[k][1] = y;
      for (int a = 1; a < 19; a++)
        for (int z = 1; z <= 6; z++) {
          int count = 0;
          for (int face : {x, y, z})
            count += face == 6 || face == (a - 1) % 6 + 1;
          truth[a][k][z - 1] = count > (a - 1) / 6;
        }
      k++;
    }
  for (int a = 1; a <= 18; a++)
    for (int h = 1 << (a - 1); h < (1 << a); h++) {
      bid[h] = a;
      par[h] = h ^ (1 << (a - 1));
      dep[h] = dep[par[h]] + 1;
    }
  return 0;
}
int done = init();
inline double prior(int s, int i) {
  return s ? 1. / 6. : (1 + (rd[i][0] != rd[i][1])) / 36.;
}
inline int at(int i, int d, int b) { return (361 * i + 19 * d + b) * 19; }
// fixed probes against a server, with compressed forward probability only if
// both are abstract
double scorepair(int i, int j, int h, const unsigned char *p, int s,
                 const double *opp) {
  int b = bid[h], d = dep[h], to = d % 2;
  int a = to ? j : i;
  double mk = (to == 1) == truth[b][i][j];
  if (to == s) {
    int m = p[a * M + h];
    if (m > 18 || (m && m <= b))
      return NAN;
    return m ? scorepair(i, j, h + (1 << (m - 1)), p, s, opp) : mk;
  }
  auto pr = opp + at(a, d, b);
  double sum = pr[0] * mk;
  for (int m = b + 1; m <= 18; m++)
    sum += pr[m] * scorepair(i, j, h + (1 << (m - 1)), p, s, opp);
  return sum;
}
EXPORT double gain(const double *p, const double *q, const unsigned char *u,
                   const unsigned char *v, const double *x, const double *y) {
  double ans = 0.;
  for (int i = 0; i < 21; i++)
    for (int j = 0; j < 6; j++) {
      double w = prior(0, i) * prior(1, j);
      if (u) {
        ans += w * (scorepair(i, j, 0, u, 0, y) - scorepair(i, j, 0, v, 1, x));
        continue;
      }
      for (int s = 0; s < 2; s++) {
        double f[19][19] = {};
        f[0][0] = 1.;
        for (int d = 0; d <= 18; d++)
          for (int b = d; b <= 18; b++) {
            if (!f[d][b])
              continue;
            const double *a =
                d % 2 ? (s ? q : y) + at(j, d, b) : (s ? x : p) + at(i, d, b);
            if ((d % 2 == 1) == truth[b][i][j])
              ans += (s ? -1 : 1) * w * f[d][b] * a[0];
            if (d < 18)
              for (int k = b + 1; k <= 18; k++)
                f[d + 1][k] += a[k] * f[d][b];
          }
      }
    }
  return ans;
}
// Contribute each hidden hand and snapshot independently to the call option
// at every public mask, then process masks in reverse numeric order.
EXPORT double optimal(int s, const double *z, const unsigned char *pure, int K,
                      const double *w) {
  const int I = s ? 6 : 21, J = s ? 21 : 6;
  vector<double> val(I * M), r(M);
  for (int k = 0; k < K; k++)
    for (int j = 0; j < J; j++) {
      auto prob = [&](int h, int a) {
        return pure ? double(pure[j * M + h] == a)
                    : z[(k * J + j) * 6859 + at(0, dep[h], bid[h]) + a];
      };
      r[0] = prior(1 - s, j) * w[k];
      for (int h = 1; h < M; h++) {
        int u = par[h];
        // Exclude my own past actions. Weight the opponent's hidden type
        // by all action probabilities observed so far.
        r[h] = r[u] * ((dep[u] % 2 == s) ? 1. : prob(u, bid[h]));
        if (r[h] == 0)
          continue;
        int b = bid[h];
        bool mine = dep[h] % 2 == s;
        double wt = r[h] * (mine ? 1. : prob(h, 0));
        if (!wt)
          continue;
        for (int i = 0; i < I; i++) {
          bool t = s ? truth[b][j][i] : truth[b][i][j];
          if (t != mine)
            val[h * I + i] += wt;
        }
      }
    }
  // All successor masks are numerically larger than their parent.
  // At our turns maximize after integrating out the opponent's type.
  // At their turns sum children, whose incoming weights include the move.
  for (int h = M - 1; h; h--) {
    int u = par[h];
    for (int i = 0; i < I; i++)
      if (dep[u] % 2 == s)
        val[u * I + i] = max(val[u * I + i], val[h * I + i]);
      else
        val[u * I + i] += val[h * I + i];
  }
  double ans = 0;
  for (int i = 0; i < I; i++)
    ans += val[i] * prior(s, i);
  return ans;
}

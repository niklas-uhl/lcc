#define _GNU_SOURCE  
#include "lcc.h"
#include <dlfcn.h>
#include <getopt.h>
#include <inttypes.h>
#include <math.h>
#include <mpi.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>
#include <limits.h>
#include "lcc_api.h"

#ifndef LCC_NO_CONFIG_H // katric: the CMake build passes its macros on the command line
#include "config.h"
#endif

#include <sched.h>

#define RUNS 1
#define WARMUP 0
#include "mpi_wrapper.h"

#ifdef HAVE_LIBLSB
#include "liblsb.h"
#endif

#ifdef HAVE_CLAMPI
#include "clampi.h"
#endif

#ifdef HAVE_SIMD
#include <omp.h>
#else
#define SERIAL
#endif

#ifdef ARM_A64FX
static double libpgt_g_hrtimer_startvalue = 0;
#endif 

#define VTAG(t) (0 * ntask + (t))
#define HTAG(t) (100 * ntask + (t))
#define PTAG(t) (200 * ntask + (t))

#define _TIMINGS 1
//#define PRINTSTATS 1
#define BIN_NUM 16

#define LIMIT 1

/* katric: state of the library calls (lcc_api.h) */
static uint64_t lcc_cache_size = 8589934592ULL;
static uint64_t lcc_local_triangles = 0;
static int lcc_trim_memory = 0;       /* katric: lcc_options.trim_memory */
static int lcc_apply_cache_sizes = 0; /* katric: lcc_options.apply_cache_sizes */
static LOCINT lcc_max_degree = 0;     /* katric: global maximum degree, with trim_memory */
static LOCINT *lcc_col = NULL;
static LOCINT *lcc_row = NULL;
static LOCINT *lcc_degree = NULL;
static float *lcc_dist = NULL;
static uint64_t N = 0; /* number of vertices: N */
static LOCINT row_bl;  /* adjacency matrix rows per block: N/(RC) */
static LOCINT col_bl;  /* adjacency matrix columns per block: N/C */
static LOCINT row_pp;  /* adjacency matrix rows per proc: N/(RC) * C = N/R */
static uint64_t degree_reduction_time = 0;
static uint64_t sort_time = 0;
static int C = 0;
static int R = 0;
static int gmyid;
static int myid;
static int gntask;
static int ntask;
static int nthreads = 1;
static int undirected = 1;
static int analyze_degree = 0;

static uint64_t nglobal_ed;
static int scale = 0;
static int edgef = 0;
static int ned = 0;

static int heuristic = 0;

static int myrow;
static int mycol;
/* katric: pmesh[MAX_PROC_I][MAX_PROC_J] removed: filled in setup, never read, and its size was the only reason for
 * the limit of 1024 ranks */
static MPI_Comm MPI_COMM_CLUSTER;

static short debug = 0;

static LOCINT *reach = NULL;
static FILE *outdebug = NULL;
static LOCINT loc_count = 0;
static STATDATA *mystats = NULL;
static unsigned int outId;
static char strmesh[10];
static char cmdLine[256];

static MPI_Comm Row_comm, Col_comm;

static void freeMem(void *p) {
  if (p)
    free(p);
}

static void prexit(const char *fmt, ...) {

  int myid;
  va_list ap;

  va_start(ap, fmt);
  MPI_Comm_rank(MPI_COMM_WORLD, &myid);
  if (0 == myid)
    vfprintf(stderr, fmt, ap);
  MPI_Finalize();
  exit(EXIT_FAILURE);
}

static void *Malloc(size_t sz) {

  void *ptr;

  ptr = (void *)malloc(sz);
  if (!ptr) {
    fprintf(stderr, "Cannot allocate %zu bytes...\n", sz);
    exit(EXIT_FAILURE);
  }
  memset(ptr, 0, sz);
  return ptr;
}

#ifdef __linux__ // katric: cpu_set_t is Linux only (unused since main() is gone)
static char *cpuset_to_cstr(cpu_set_t *mask, char *str)
{
char *ptr = str;
int i, j, entry_made = 0;
for (i = 0; i < CPU_SETSIZE; i++) {
if (CPU_ISSET(i, mask)) {
int run = 0;
entry_made = 1;
for (j = i + 1; j < CPU_SETSIZE; j++) {
if (CPU_ISSET(j, mask)) run++;
else break;
}
if (!run)
sprintf(ptr, "%d,", i);
else if (run == 1) {
sprintf(ptr, "%d,%d,", i, i + 1);
i++;
} else {
sprintf(ptr, "%d-%d,", i, i + run);
i += run;
}
while (*ptr != 0) ptr++;
}
}
ptr -= entry_made;
*ptr = 0;
return(str);
}
#endif


/*
 * Print statistics
 */
static void prstat(uint64_t val, const char *msg, int det) {

  if(debug == 0)
    return;

  int myid, ntask, i, j, w1, w2, min, max;
  uint64_t t, *v = NULL;
  double m, s;

  MPI_Comm_rank(MPI_COMM_CLUSTER, &myid);
  MPI_Comm_size(MPI_COMM_CLUSTER, &ntask);

  if (myid == 0)
    v = (uint64_t *)Malloc(ntask * sizeof(*v));

  MPI_Gather(&val, 1, MPI_UNSIGNED_LONG_LONG, v, 1, MPI_UNSIGNED_LONG_LONG, 0,
             MPI_COMM_CLUSTER);

  if (myid == 0) {
    t = 0;
    m = s = 0.0;
    min = max = 0;
    for (i = 0; i < ntask; i++) {
      if (v[i] < v[min])
        min = i;
      if (v[i] > v[max])
        max = i;
      t += v[i];
      m += (double)v[i];
      s += (double)v[i] * (double)v[i];
    }
    m /= ntask;
    s = sqrt((1.0 / (ntask - 1)) * (s - ntask * m * m));

    fprintf(stdout, "%s", msg);
    if (det) {
      for (w1 = 0, val = ntask; val; val /= 10, w1++)
        ;
      for (w2 = 0, val = v[max]; val; val /= 10, w2++)
        ;

      fprintf(stdout, "\n");
      for (i = 0; i < R; i++) {
        fprintf(stdout, " ");
        for (j = 0; j < C; j++) {
          fprintf(stdout, "%*d: %*" PRIu64 "  ", w1, i * C + j, w2,
                  v[i * C + j]);
        }
        fprintf(stdout, "\n");
      }
    }
    fprintf(stdout,
            " [total=%" PRIu64 ", mean=%.2lf, stdev=%.2lf, min(%d)=%" PRIu64
            ", max(%d)=%" PRIu64 "]\n",
            t, m, s, min, v[min], max, v[max]);

    free(v);
  }
  return;
}

static void *Realloc(void *ptr, size_t sz) {

  void *lp;

  lp = (void *)realloc(ptr, sz);
  if (!lp && sz) {
    fprintf(stderr, "Cannot reallocate to %zu bytes...\n", sz);
    exit(EXIT_FAILURE);
  }
  return lp;
}

static FILE *Fopen(const char *path, const char *mode) {

  FILE *fp = NULL;
  fp = fopen(path, mode);
  if (!fp) {
    fprintf(stderr, "Cannot open file %s...\n", path);
    exit(EXIT_FAILURE);
  }
  return fp;
}

static uint64_t getFsize(FILE *fp) {

  int rv;
  uint64_t size = 0;

  rv = fseek(fp, 0, SEEK_END);
  if (rv != 0) {
    fprintf(stderr, "SEEK END FAILED\n");
    if (ferror(fp))
      fprintf(stderr, "FERROR SET\n");
    exit(EXIT_FAILURE);
  }

  size = ftell(fp);
  rv = fseek(fp, 0, SEEK_SET);

  if (rv != 0) {
    fprintf(stderr, "SEEK SET FAILED\n");
    exit(EXIT_FAILURE);
  }

  return size;
}
/*
 * Duplicates vertices to make graph undirected
 *
 */
static uint64_t *mirror(uint64_t *ed, uint64_t *ned) {

  uint64_t i, n;

  if (undirected == 1) {
    ed = (uint64_t *)Realloc(ed, (ned[0] * 4) * sizeof(*ed));

    n = 0;
    for (i = 0; i < ned[0]; i++) {
      if (ed[2 * i] != ed[2 * i + 1]) {
        ed[2 * ned[0] + 2 * n] = ed[2 * i + 1];
        ed[2 * ned[0] + 2 * n + 1] = ed[2 * i];
        n++;
      }
    }
    ned[0] += n;
  }
  return ed;
}

/*
 * Read graph data from file
 */
static uint64_t read_graph(int myid, int ntask, const char *fpath,
                           uint64_t **edge) {
#define ALLOC_BLOCK (2 * 1024)

  uint64_t *ed = NULL;
  uint64_t i, j;
  uint64_t n, nmax;
  uint64_t size;
  int64_t off1, off2;

  int64_t rem;
  FILE *fp;
  char str[MAX_LINE];

  fp = Fopen(fpath, "r");

  size = getFsize(fp);
  rem = size % ntask;
  off1 = (size / ntask) * myid + ((myid > rem) ? rem : myid);
  off2 = (size / ntask) * (myid + 1) + (((myid + 1) > rem) ? rem : (myid + 1));

  if (myid < (ntask - 1)) {
    fseek(fp, off2, SEEK_SET);
    fgets(str, MAX_LINE, fp);
    off2 = ftell(fp);
  }
  fseek(fp, off1, SEEK_SET);
  if (myid > 0) {
    fgets(str, MAX_LINE, fp);
    off1 = ftell(fp);
  }

  n = 0;
  nmax = ALLOC_BLOCK; // must be even
  ed = (uint64_t *)Malloc(nmax * sizeof(*ed));
  uint64_t lcounter = 0;
  uint64_t nedges = -1;
  int comment_counter = 0;

  /* read edges from file */
  while (ftell(fp) < off2) {

    // Read the whole line
    fgets(str, MAX_LINE, fp);

    // Strip # from the beginning of the line
    if (strstr(str, "#") != NULL || strstr(str, "%") != NULL) {
      // fprintf(stdout, "\nreading line number %"PRIu64": %s\n", lcounter,
      // str);
      if (strstr(str, "Nodes:")) {
        sscanf(str, "# Nodes: %" PRIu64 " Edges: %" PRIu64 "\n", &i, &nedges);
        fprintf(stdout, "N=%" PRIu64 " E=%" PRIu64 "\n", i, nedges);
      }
      comment_counter++;
    } else if (str[0] != '\0') {
      lcounter++;
      // Read edges
      sscanf(str, "%" PRIu64 " %" PRIu64 "\n", &i, &j);

      if (i >= N || j >= N) {
        fprintf(stderr, "[%d] In file %s line %" PRIu64
                        " found invalid edge in %s for N=%" PRIu64 ": (%" PRIu64
                        ", %" PRIu64 ")\n",
                myid, fpath, lcounter, str, N, i, j);
        exit(EXIT_FAILURE);
      }

      if (n >= nmax) {
        nmax += ALLOC_BLOCK;
        ed = (uint64_t *)Realloc(ed, nmax * sizeof(*ed));
      }
      ed[n] = i;
      ed[n + 1] = j;
      n += 2;
    }
  }
  fclose(fp);

  n /= 2; // number of ints -> number of edges
  *edge = mirror(ed, &n);
  return n;
#undef ALLOC_BLOCK
}

/*
 *  select one root vertex randomly
 */

/*
 * Generate RMAT graph calling make_graph function
 */
/* katric: gen_graph() (graph500 RMAT generator for the old main) removed */

static int cmpedge_1d(const void *p1, const void *p2) {
  uint64_t *l1 = (uint64_t *)p1;
  uint64_t *l2 = (uint64_t *)p2;
  if (l1[0] < l2[0])
    return -1;
  if (l1[0] > l2[0])
    return 1;
  if (l1[1] < l2[1])
    return -1;
  if (l1[1] > l2[1])
    return 1;
  return 0;
}

static void dump_edges(uint64_t *ed, uint64_t nedge, const char *path) {

  uint64_t i;
  qsort(ed, nedge, sizeof(uint64_t[2]), cmpedge_1d);
  FILE *fout = Fopen(path, "w+");
  fflush(stdout);

  for (i = 0; i < nedge; i++)
    fprintf(fout, "%" PRIu64 "\t%" PRIu64 "\n", ed[2 * i], ed[2 * i + 1]);

  fprintf(fout, "\n");
  return;
}

/*
 * Graph Partitioning
 *
 * MPI exchange edges based on 2-D partitioning
 */
static uint64_t part_graph(int myid, int ntask, uint64_t **ed, uint64_t nedge,
                           int part_mode) {

  uint64_t i;

  uint64_t *s_ed = NULL;
  uint64_t *r_ed = *ed;

  uint64_t totrecv;

  uint64_t *soff = NULL;
  uint64_t *roff = NULL;
  uint64_t *send_n = NULL;
  uint64_t *recv_n = NULL;

  int *pmask = NULL;

  int n, p;
  MPI_Status *status;
  MPI_Request *request;

  /* compute processor mask for edges */
  pmask = (int *)Malloc(nedge * sizeof(*pmask));
  send_n = (uint64_t *)Malloc(ntask * sizeof(*send_n));
  for (i = 0; i < nedge; i++) {
    if (part_mode == 1) {
      pmask[i] = r_ed[2 * i] % ntask; // 1D partiorning

    } else
      pmask[i] = EDGE2PROC(r_ed[2 * i], r_ed[2 * i + 1]);
    send_n[pmask[i]]++;
  }

  /* sort edges by owner process (recv_n is used as a tmp) */
  soff = (uint64_t *)Malloc(ntask * sizeof(*soff));
  soff[0] = 0;
  for (p = 1; p < ntask; p++)
    soff[p] = soff[p - 1] + send_n[p - 1];

  recv_n = (uint64_t *)Malloc(ntask * sizeof(*recv_n));
  memcpy(recv_n, soff, ntask * sizeof(*soff));

  s_ed = (uint64_t *)Malloc(2 * nedge * sizeof(*s_ed));
  for (i = 0; i < nedge; i++) {
    s_ed[2 * recv_n[pmask[i]]] = r_ed[2 * i];
    s_ed[2 * recv_n[pmask[i]] + 1] = r_ed[2 * i + 1];
    recv_n[pmask[i]]++;
  }
  /* to proc k must be send send_n[k] edges starting at s_ei[soff[k]] */
  MPI_Alltoall(send_n, 1, MPI_UNSIGNED_LONG_LONG, recv_n, 1,
               MPI_UNSIGNED_LONG_LONG, MPI_COMM_CLUSTER);
  if (send_n[myid] != recv_n[myid]) {
    fprintf(stderr, "[%d] Error in %s:%d\n", myid, __func__, __LINE__);
    exit(EXIT_FAILURE);
  }

  roff = (uint64_t *)Malloc(ntask * sizeof(*roff));
  roff[0] = 0;
  totrecv = recv_n[0];
  for (p = 1; p < ntask; p++) {
    totrecv += recv_n[p];
    roff[p] = roff[p - 1] + recv_n[p - 1];
  }
  r_ed = (uint64_t *)Realloc(r_ed, 2 * totrecv * sizeof(*r_ed));

  status = (MPI_Status *)Malloc(ntask * sizeof(*status));
  request = (MPI_Request *)Malloc(ntask * sizeof(*request));

  /* post RECVs */
  for (p = 0, n = 0; p < ntask; p++) {
    if (recv_n[p] == 0 || p == myid)
      continue;
    MPI_Irecv(r_ed + 2 * roff[p], 2 * recv_n[p], MPI_UNSIGNED_LONG_LONG, p,
              PTAG(p), MPI_COMM_CLUSTER, request + n);
    n++;
  }
  /* do the SENDs */
  memcpy(r_ed + 2 * roff[myid], s_ed + 2 * soff[myid],
         2 * send_n[myid] * sizeof(*s_ed));
  for (p = 0; p < ntask; p++) {
    if (send_n[p] == 0 || p == myid)
      continue;
    MPI_Send(s_ed + 2 * soff[p], 2 * send_n[p], MPI_UNSIGNED_LONG_LONG, p,
             PTAG(myid), MPI_COMM_CLUSTER);
  }
  MPI_Waitall(n, request, status);

  free(s_ed);
  free(send_n);
  free(soff);
  free(roff);
  free(recv_n);
  free(pmask);
  free(status);
  free(request);

  *ed = r_ed;
  return totrecv;
}

/*
 * Compare Edges
 *
 * Compares Edges p1 (a,b) with p2 (c,d) according to the following algorithm:
 * First compares the nodes where edges are assigned, if they are on the same
 * processor than compares
 * tail and than head
 */
static int cmpedge(const void *p1, const void *p2) {
  uint64_t *l1 = (uint64_t *)p1;
  uint64_t *l2 = (uint64_t *)p2;
  if (EDGE2PROC(l1[0], l1[1]) < EDGE2PROC(l2[0], l2[1]))
    return -1;
  if (EDGE2PROC(l1[0], l1[1]) > EDGE2PROC(l2[0], l2[1]))
    return 1;
  if (l1[0] < l2[0])
    return -1;
  if (l1[0] > l2[0])
    return 1;
  if (l1[1] < l2[1])
    return -1;
  if (l1[1] > l2[1])
    return 1;
  return 0;
}

static LOCINT degree_reduction(int myid, int ntask, uint64_t **ed,
                               uint64_t nedge, uint64_t **edrem, LOCINT *ner) {
  uint64_t u = -1, v = -1, next_u = -1, next_v = -1, prev_u = -1;
  uint64_t i, j;
  uint64_t *n_ed = NULL; // new edge list
  uint64_t *o_ed = NULL; // removed edge list
  uint64_t *r_ed = NULL; // input edge list

  uint64_t ncouple = 0;

  uint64_t nod = 0, ne = 0, pnod = 0, skipped = 0; // vrem=0;

  // Graph partitioning 1-D
  if (ntask > 1)
    nedge = part_graph(myid, ntask, ed, nedge, 1);

  // Sort Edges (u,v) by u
  qsort(*ed, nedge, sizeof(uint64_t[2]), cmpedge_1d);
  r_ed = *ed;

  // dump_edges(r_ed, nedge,"Degree Reduction Edges 1-D");
  n_ed = (uint64_t *)Malloc(2 * nedge * sizeof(*n_ed));
  o_ed = (uint64_t *)Malloc(2 * nedge * sizeof(*o_ed));

  fprintf(stdout, "[rank %d] Memory allocated\n", myid);

  // katric: nothing to scan on a rank without edges (nedge - 1 wrapped around, and the last-edge check read
  // r_ed[-2]); the part_graph() calls below are collective and still run
  if (nedge > 0) {
  for (i = 0; i < nedge - 1; i++) {
    u = r_ed[2 * i];
    v = r_ed[2 * i + 1]; // current is ( u,v )    next pair is next_u, next_t
                         // based on index j
    j = 2 * i + 2;
    next_u = r_ed[j];
    next_v = r_ed[j + 1];
    if ((u == v) || ((u == next_u) && (v == next_v))) { // Skip
      skipped++;
      prev_u = u;
      continue;
    }
    if ((u != next_u) && (u != prev_u)) {
      // This is a 1-degre remove
      o_ed[2 * nod] = v;
      o_ed[2 * nod + 1] = u;
      nod++;
    } else { // this is a first of a series or within a series
      n_ed[2 * ne] = u;
      n_ed[2 * ne + 1] = v;
      ne++;
    }
    prev_u = u;
  }
  // Check last edge
  u = r_ed[2 * nedge - 2];
  v = r_ed[2 * nedge - 1];
  if (u == prev_u) {
    n_ed[2 * ne] = u;
    n_ed[2 * ne + 1] = v;
    ne++;
  } else if (u != v) { // 1-degree store v before u
    o_ed[2 * nod] = v;
    o_ed[2 * nod + 1] = u;
    nod++;
  }
  } // katric: if (nedge > 0)

  fprintf(stdout, "[rank %d] Edges removed during fist step %lu\n", myid, nod);
  // 1-degree vertices (nod )removed
  // HERE n_ed contains the new edges list
  // o_ed contains removed edges list
  if (ntask > 1)
    nod = part_graph(myid, ntask, &o_ed, nod, 1); // partition removed edges

  // sort partitioned edges
  // Sort Edges (u,v) by u
  qsort(o_ed, nod, sizeof(uint64_t[2]), cmpedge_1d);

  // dump_edges(o_ed, nod, "edges removed");

  // remove edges for vertices removed in the previous step
  if (nod > 0) {
    // Number of edges left after 1-degree removal
    nedge = ne;
    // nod is the number of edges we need to remove after exchange
    // nedge are the number of edges we
    ne = 0;
    for (i = 0; i < nedge; i++) {
      // This is required to solve the case when two vertices are connected
      // between them but
      // disconnected from all the others
      // katric: pnod < nod first (was second, so o_ed[2 * nod] past the end was read), also in the if below
      while ((pnod < nod) && (n_ed[2 * i] > o_ed[2 * pnod])) {
        ncouple++;
        pnod++;
      }

      if ((pnod < nod) && (n_ed[2 * i] == o_ed[2 * pnod]) &&
          (n_ed[2 * i + 1] == o_ed[2 * pnod + 1])) {
        pnod++;
        // skip this
        continue;
      } else {
        // save this in the remaining edges
        r_ed[2 * ne] = n_ed[2 * i];
        r_ed[2 * ne + 1] = n_ed[2 * i + 1];
        ne++;
      }
    }
  } else
    memcpy(r_ed, n_ed, 2 * ne * sizeof(r_ed));

  fprintf(stdout, "[rank %d] Edges removed during second step %lu\n", myid,
          pnod);
  fprintf(stdout, "[rank %d] Couple of edges removed %lu\n", myid, ncouple);

  // dump_edges(r_ed,ne, "GRAPH FOR CSC");
  *ner = pnod;   // How many vertices have been removed
  *edrem = o_ed; // Array of removed edges
  // o_ed = NULL;  // ATTENZIONE !!
  free(n_ed);
  // free(o_ed);   //ATTENZIONE !! ???
  return ne;
}

/*
 *
 * ed   array with edges
 * ned  number of edges
 * deg  array with degrees
 *
 */
static void print_degrees(FILE *outf, LOCINT ned, LOCINT *ed, LOCINT *in_degree, LOCINT *out_degree) {

  for (int i = 0; i < ned; i++) {
    in_degree[ed[2 * i]]++;
    out_degree[ed[2 * i + 1]]++;
  }
  MPI_Allreduce(MPI_IN_PLACE, in_degree, N, LOCINT_MPI, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, out_degree, N, LOCINT_MPI, MPI_SUM, MPI_COMM_WORLD);

  if (outf) {
    if (myid == 0) {
      fprintf(outf, "ID\tin\tout\n");
      for (int i = 0; i < N; i++) {
        fprintf(outf, "%d\t%d\t%d\n", i, in_degree[i], out_degree[i]);
      }
    }
  }
}

static void init_rand(int mode) {
  uint64_t seed = DEFAULT_SEED;
  if (mode == 1) {
    struct timeval time;
    gettimeofday(&time, NULL);
    seed = getpid() + time.tv_sec + time.tv_usec;
  }
  srand48(seed);
}

static uint64_t norm_graph(uint64_t *ed, uint64_t ned, LOCINT *deg) {

  uint64_t l, n;

  if (ned == 0)
    return 0;

  qsort(ed, ned, sizeof(uint64_t[2]), cmpedge);
  // record degrees considering multiple edges
  // and self-loop and remove them from edge list
  if (deg != NULL)
    deg[GI2LOCI(ed[0])]++;
  for (n = l = 1; n < ned; n++) {

    if (deg != NULL)
      deg[GI2LOCI(ed[0])]++;
    if (((ed[2 * n] !=
          ed[2 * (n - 1)]) || // Check if two consecutive heads are different
         (ed[2 * n + 1] != ed[2 * (n - 1) + 1])) && // Check if two consecutive
                                                    // tails are different
        (ed[2 * n] != ed[2 * n + 1])) {             // It is not a "cappio"

      ed[2 * l] = ed[2 * n]; // since it is not a "cappio" and is not a
                             // duplicate edge, copy it in the final edge array
      ed[2 * l + 1] = ed[2 * n + 1];
      l++;
    }
  }
  return l;
}

// probably unneeded
static int verify_32bit_fit(uint64_t *ed, uint64_t ned) {

  uint64_t i;

  for (i = 0; i < ned; i++) {
    uint64_t v;

    v = GI2LOCI(ed[2 * i]);
    if (v >> (sizeof(LOCINT) * 8)) {
      fprintf(stdout, "[%d] %" PRIu64 "=GI2LOCI(%" PRIu64
                      ") won't fit in a 32-bit word\n",
              myid, v, ed[2 * i]);
      return 0;
    }
    v = GJ2LOCJ(ed[2 * i + 1]);
    if (v >> (sizeof(LOCINT) * 8)) {
      fprintf(stdout, "[%d] %" PRIu64 "=GJ2LOCJ(%" PRIu64
                      ") won't fit in a 32-bit word\n",
              myid, v, ed[2 * i + 1]);
      return 0;
    }
  }
  return 1;
}

/*
 * Build compressed sparse row
 *
 */

static void build_csc(uint64_t *ed, uint64_t ned, LOCINT **col, LOCINT **row) {

  LOCINT *r, *c, *tmp, i;

  /* count edges per col */
  tmp = (LOCINT *)Malloc(col_bl * sizeof(*tmp));
  for (i = 0; i < ned; i++)
    tmp[GJ2LOCJ(ed[2 * i + 1])]++; // Here we have the local degree (number of
                                   // edges for each local row)
  /* compute csc col[] vector with nnz in last element */
  c = (LOCINT *)Malloc((col_bl + 1) * sizeof(*c));
  c[0] = 0;
  for (i = 1; i <= col_bl; i++)
    c[i] = c[i - 1] + tmp[i - 1]; // Sum to the previous index the local degree.
  /* fill csc row[] vector */
  memcpy(tmp, c, col_bl * sizeof(*c)); /* no need to copy last int (nnz) */
  r = (LOCINT *)Malloc(ned * sizeof(*r));
  for (i = 0; i < ned; i++) {
    r[tmp[GJ2LOCJ(ed[2 * i + 1])]] = GI2LOCI(ed[2 * i]);
    tmp[GJ2LOCJ(ed[2 * i + 1])]++;
  }
  free(tmp);
  *row = r;
  *col = c;
  return;
}

/*
 * Compare unsigned local values
 */
static int cmpuloc(const void *p1, const void *p2) {

  LOCINT l1 = *(LOCINT *)p1;
  LOCINT l2 = *(LOCINT *)p2;
  if (l1 < l2)
    return -1;
  if (l1 > l2)
    return 1;
  return 0;
}

static void dump_array(const char *name, LOCINT *arr, int n) {

  FILE *fp = NULL;
  char fname[MAX_LINE];
  int myid;
  int i;

  MPI_Comm_rank(MPI_COMM_CLUSTER, &myid);
  snprintf(fname, MAX_LINE, "%s_%d", name, myid);
  fp = Fopen(fname, "a");

  for (i = 0; i < n; i++)
    fprintf(fp, " %d,", arr[i]);

  fprintf(fp, "\n");
  fclose(fp);
  return;
}

static void analyze_deg(LOCINT *deg, int n) {

  int i, curr_index = 0, new_count;
  char fname[256];

  LOCINT *deg_unique = (LOCINT *)Malloc(col_bl * sizeof(*deg_unique));
  LOCINT *deg_count = (LOCINT *)Malloc(col_bl * sizeof(*deg_count));

  memcpy(deg_unique, deg, col_bl * sizeof(*deg_unique));
  qsort(deg_unique, n, sizeof(LOCINT), cmpuloc);

  deg_count[curr_index] = 1;

  for (i = 1; i < n; i++) {
    if (deg_unique[i] == deg_unique[curr_index]) {
      deg_count[curr_index]++;
    } else {
      curr_index++;
      deg_unique[curr_index] = deg_unique[i];
      deg_count[curr_index] = 1;
    }
  }
  new_count = curr_index + 1;

  int bin_count = 16;
  LOCINT bin_limits[16] = {0, 1, 2,  3,   4,    5,     6,      7,
                           8, 9, 10, 100, 1000, 10000, 100000, 10000000};
  // int bin_count = sizeof(bin_limits);

  LOCINT *bins = NULL;
  bins = (LOCINT *)Malloc(bin_count * sizeof(*bins));

  memset(bins, 0, bin_count * sizeof(*bins));

  i = new_count - 1;
  int curr_bin = (bin_count - 1);

  while (i > -1) {
    if (deg_unique[i] >= bin_limits[curr_bin]) {
      bins[curr_bin] += deg_count[i];
      i--;
    } else {
      curr_bin--;
      if (curr_bin < 0)
        break;
    }
  }

  // dump_deg(deg_unique, deg_count, new_count);

  snprintf(fname, 256, "degree_stats_%d", outId);
  dump_array(fname, bins, bin_count);

  freeMem(deg_unique);
  freeMem(deg_count);
}

enum {
  s_minimum,
  s_firstquartile,
  s_median,
  s_thirdquartile,
  s_maximum,
  s_mean,
  s_std,
  s_LAST
};

static int compare_doubles(const void *a, const void *b) {

  double aa = *((const double *)a);
  double bb = *((const double *)b);

  return (aa < bb) ? -1 : (aa == bb) ? 0 : 1;
}

static void get_statistics(const double x[], int n, double r[s_LAST]) {

  double temp;
  int i;

  /* Compute mean. */
  temp = 0;
  for (i = 0; i < n; ++i)
    temp += x[i];
  temp /= n;
  r[s_mean] = temp;

  /* Compute std. dev. */
  temp = 0;
  for (i = 0; i < n; ++i)
    temp += (x[i] - r[s_mean]) * (x[i] - r[s_mean]);
  temp /= n - 1;
  r[s_std] = sqrt(temp);
  r[s_std] /= (r[s_mean] * r[s_mean] * sqrt(n - 1));

  /* Sort x. */
  double *xx = (double *)Malloc(n * sizeof(double));
  memcpy(xx, x, n * sizeof(double));
  qsort(xx, n, sizeof(double), compare_doubles);

  /* Get order statistics. */
  r[s_minimum] = xx[0];
  r[s_firstquartile] = (xx[(n - 1) / 4] + xx[n / 4]) * .5;
  r[s_median] = (xx[(n - 1) / 2] + xx[n / 2]) * .5;
  r[s_thirdquartile] = (xx[n - 1 - (n - 1) / 4] + xx[n - 1 - n / 4]) * .5;
  r[s_maximum] = xx[n - 1];

  /* Clean up. */
  free(xx);
}

static void print_stats(double *teps, int n) {

  int i;
  double stats[s_LAST];

  for (i = 0; i < n; i++)
    teps[i] = 1.0 / teps[i];

  get_statistics(teps, n, stats);

  fprintf(stdout, "TEPS statistics:\n");
  fprintf(stdout, "\t   harm mean: %lf\n", 1.0 / stats[s_mean]);
  fprintf(stdout, "\t   harm stdev: %lf\n", stats[s_std]);
  fprintf(stdout, "\t   median: %lf\n", 1.0 / stats[s_median]);
  fprintf(stdout, "\t   minimum: %lf\n", 1.0 / stats[s_maximum]);
  fprintf(stdout, "\t   maximum: %lf\n", 1.0 / stats[s_minimum]);
  fprintf(stdout, "\tfirstquartile: %lf\n", 1.0 / stats[s_firstquartile]);
  fprintf(stdout, "\tthirdquartile: %lf\n", 1.0 / stats[s_thirdquartile]);
  return;
}

static void usage(const char *pname) {
  prexit(
      "Usage:\n"
      "-p RxC"
      "\t Specify #rows and #columns in processor mesh. (Currently only 1D (e.g. R=1) implemented!)\n"
      "* To process a graph read from file:\n"
      "-f <graph file> -n <# vertices>\n"
      "* To generate a graph using R-MAT\n"
      "-S <scale> -E <edge factor>\n"
      "* Generic options:\n"
      "-H"
      "\t Use one-degree reduction\n"
      "-o <path to output file>"
      "\t Output LCC scores to file\n"
      "-d <path to dump graph>"
      "\t Dump the graph to file\n"
      "-D"
      "\tPrint debug messages\n"
      "-U"
      "\tDO NOT make graph Undirected (use if graph is directed!)\n"
      "-a"
      "\tperform degree analysis\n"
      );
  return;
}


static LOCINT bin_search(LOCINT *arr, int l, int r, LOCINT x){
	while (l <= r) {
		int m = l + (r - l) / 2;
		if (arr[m] == x) return 1;
		if (arr[m] < x) l = m + 1;
		else r = m - 1;
	}
        return 0;
}

static void set_clampi_params(uint64_t ht_size, uint64_t mem_size) {
  char *mem_str = (char*) malloc(24);
  char *ht_str = (char*) malloc(24);

  sprintf(mem_str, "%" PRIu64, ht_size);
  sprintf(ht_str, "%" PRIu64, mem_size);
  setenv("CL_MEM_SIZE", mem_str, 1);
  setenv("CL_HT_ENTRIES", ht_str, 1);
  free(mem_str);
  free(ht_str);
#ifdef HAVE_CLAMPI
  /* katric: CLaMPI read the variables above in cl_init() already, so as published they had no effect. With
   * apply_cache_sizes they do. The parameter names are swapped: ht_size is the memory, mem_size the entries. The
   * entries are capped at 2^31 - 1 (CLaMPI counts 2 * entries in 32 bits; atoi() of the variable could not hold
   * more either). */
  if (lcc_apply_cache_sizes)
    cl_set_sizes(ht_size, (uint32_t)MIN(mem_size, (uint64_t)INT32_MAX));
#endif
}

// user-defined eviction score
static double own_score(double penalty, double lasthit, double val) {
  return val;
}

#ifdef HAVE_SIMD
static void lcc_func_bin_simd(LOCINT *col, LOCINT *row, float *output) {
  LOCINT i = 0;
  int dest_get;
  LOCINT jj = 0;
  LOCINT vv = 0;
  uint64_t counter = 0; /* katric: triangles at one vertex, was LOCINT (32-bit: a hub can have more) */
  LOCINT gvid = 0;
  LOCINT r_off[2] = {0, 0};
  LOCINT row_offset, off_start = 0;
  LOCINT r_offset;
  float lcc = 0;
  // Variable for SIMD
  LOCINT c = 0;
  static uint64_t local_counter = 0; /* katric: was LOCINT, see counter */
  static LOCINT j = 0;
  static int tid;
  uint64_t reduction[nthreads]; /* katric: was LOCINT, see counter */

  LOCINT len_keys, len_tree;
  LOCINT *tree, *keys;
  LOCINT curr;
  LOCINT ratio;
  LOCINT offset;

  LOCINT col_miss = 0;
  LOCINT row_miss = 0;
  /* katric: with trim_memory, the maximum degree (at least 1 entry: Malloc exits on a null pointer) */
  uint64_t remote_buffer_size = lcc_trim_memory ? MAX(1, lcc_max_degree) : row_pp;
  LOCINT *adj_v_remote_prim = (LOCINT *)Malloc(remote_buffer_size * sizeof(LOCINT));
  LOCINT *adj_v_remote_sec = (LOCINT *)Malloc(remote_buffer_size * sizeof(LOCINT));
  LOCINT *adj_v;
  LOCINT *adj_local;

#ifdef HAVE_CLAMPI
  CMPI_Win win_col;
  CMPI_Win win_row;
  // cl_stats_full *col_stats = NULL;
  // cl_stats_full *row_stats = NULL;
  // row_stats = malloc(sizeof(cl_stats_full));
  // col_stats = malloc(sizeof(cl_stats_full));
#else
  MMPI_WIN win_col;
  MMPI_WIN win_row;
#endif

  int gres;
  int it;

#ifdef HAVE_LIBLSB
  LSB_Set_Rparam_long("V", N);
  LSB_Set_Rparam_long("E", nglobal_ed);
  LSB_Set_Rparam_int("nranks", gntask);
  LSB_Set_Rparam_int("myrank", gmyid);
#endif

#ifdef HAVE_CLAMPI
  // configure clampi cache size
  uint64_t cache_size = lcc_cache_size; // katric: was 8589934592 (8 GiB), now lcc_options.clampi_cache_size
  /* katric: NO EFFECT, as published. set_clampi_params() sets CL_MEM_SIZE / CL_HT_ENTRIES, but CLaMPI reads them
   * only in cl_init(), which ran before (main() called it at startup, lcc_setup() does too). The caches get CLaMPI's
   * defaults (128 MiB, 2000 entries, then its adaptive scheme), or what the environment held at startup. So no
   * O(N) cache memory either, and index_size > cache_size (row_mem_size wraps around) does no harm.
   * With apply_cache_sizes the sizes take effect (set_clampi_params()). */
  uint64_t index_size = N * 8 * 0.4;
  /* katric: with apply_cache_sizes, row_mem_size would wrap around */
  if (lcc_apply_cache_sizes && index_size >= cache_size)
    prexit("LCC: the offsets cache needs %" PRIu64 " bytes (3.2 N), more than the cache size of %" PRIu64
           " bytes (--lcc-cache-size).\n", index_size, cache_size);
  uint64_t row_mem_size = cache_size - index_size;
  uint64_t non_local_size = (nglobal_ed - ned) * 8;
  double mem_factor = MIN(1, row_mem_size / (double) non_local_size);
  uint64_t row_ht_entries = N * pow(mem_factor, 2);

  /* katric: always-cache, which windows got with the published CLaMPI whatever was requested (its window mode
   * bug, fixed on CLaMPI's katric branch, whose default is now the documented transparent mode: invalidate on every
   * flush). The windows are read-only during the kernel, so caching across flushes is safe. */
  MPI_Info clampi_info;
  MPI_Info_create(&clampi_info);
  MPI_Info_set(clampi_info, CLAMPI_MODE, CLAMPI_ALWAYS_CACHE);

  set_clampi_params(index_size, index_size / 2);
  /* katric: (col_bl + 1) entries, was col_bl: the kernel gets col[v] and col[v + 1], one entry past the window for
   * the last local vertex (MPI_ERR_RMA_RANGE with Open MPI) */
  CMPI_Win_create(col, (col_bl + 1) * sizeof(LOCINT), sizeof(LOCINT), clampi_info,
                  Row_comm, &win_col);

  set_clampi_params(row_mem_size, row_ht_entries);
  CMPI_Win_create(row, col[col_bl] * sizeof(LOCINT), sizeof(LOCINT),
                  clampi_info, Row_comm, &win_row);
  MPI_Info_free(&clampi_info);

  MMPI_WIN_LOCK_ALL(0, win_col.win);
  MMPI_WIN_LOCK_ALL(0, win_row.win);
#else
  /* katric: (col_bl + 1) entries, was col_bl (see above) */
  MMPI_WIN_CREATE(col, (col_bl + 1) * sizeof(LOCINT), sizeof(LOCINT), MPI_INFO_NULL,
                  Row_comm, &win_col);
  MMPI_WIN_CREATE(row, col[col_bl] * sizeof(LOCINT), sizeof(LOCINT),
                  MPI_INFO_NULL, Row_comm, &win_row);
  MMPI_WIN_LOCK_ALL(0, win_col);
  MMPI_WIN_LOCK_ALL(0, win_row);
#endif

#ifdef HAVE_LIBLSB
#ifdef HAVE_CLAMPI
  LSB_Set_Rparam_string("type", "CLAMPI");
  LSB_Set_Rparam_string("order", "NO_REORDER");
  LSB_Set_Rparam_long("mem_size", row_mem_size);
  LSB_Set_Rparam_long("ht_entries", row_ht_entries);
#else
  LSB_Set_Rparam_string("type", "MPI");
#endif
#endif

#pragma omp threadprivate(local_counter, tid)
#pragma omp parallel
  tid = omp_get_thread_num();

  for (it = 0; it < RUNS + WARMUP; it++) {
    col_miss = 0;
    row_miss = 0;

    LOCINT nget = 0;
    LOCINT nlocal = 0;
#ifdef HAVE_LIBLSB
    LSB_Res();
#endif

    for (i = 0; i < col_bl; i++) {

      row_offset = col[i + 1] - col[i];
      if (row_offset < 2)
        continue;  // here you can compute degree like deg[i] = row_offset
      adj_local = &row[col[i]];
      counter = 0;
#pragma omp parallel
      {
        local_counter = 0;
      }

      for (c = 0; c < nthreads; c++)
        reduction[c] = 0;

      gvid = LOCI2GI(adj_local[0]);  // offset gvid in proc dest_get is gvid % C
      dest_get = VERT2PROC(gvid);
      off_start = GJ2LOCJ(gvid);

      adj_v = adj_v_remote_prim;
      // adjacency of the first neighbour
      if (dest_get != myid) {
#ifdef HAVE_CLAMPI
        gres = CMPI_Get(r_off, 2, MPI_UINT32_T, dest_get, off_start, 2, MPI_UINT32_T, win_col);
        if (gres != CL_HIT) {
          col_miss++;
          CMPI_Win_flush(dest_get, win_col);
        }
#else
        MMPI_GET(r_off, 2, MPI_UINT32_T, dest_get, off_start, 2, MPI_UINT32_T, win_col);
        MMPI_WIN_FLUSH(dest_get, win_col);
#endif
#ifdef HAVE_CLAMPI
        gres =
            CMPI_Get(adj_v, r_off[1] - r_off[0], MPI_UINT32_T, dest_get,
                     r_off[0], r_off[1] - r_off[0], MPI_UINT32_T, win_row);  //user-defined score: r_off[1] - r_off[0]
        if (gres != CL_HIT) {
          row_miss++;
          CMPI_Win_flush(dest_get, win_row);
        }
#else
        MMPI_GET(adj_v, r_off[1] - r_off[0], MPI_UINT32_T, dest_get,
                 r_off[0], r_off[1] - r_off[0], MPI_UINT32_T, win_row);
        MMPI_WIN_FLUSH(dest_get, win_row);
#endif
        nget++;
      } else {
        r_off[0] = col[off_start];
        r_off[1] = col[off_start + 1];
        adj_v = &row[r_off[0]];
        nlocal++;
      }
      r_offset = r_off[1] - r_off[0];

      for (jj = 0; jj < row_offset; jj++) {
        // preparation for computation of current vertex
        // undirected version, jj offset to only intersect with the upper triangle
        offset = undirected * jj;
        if (r_offset < (row_offset - offset)) {
          len_tree = row_offset - offset;
          len_keys = r_offset;
          tree = adj_local + offset;
          keys = adj_v;
          curr = LOCJ2GJ(i);
        } else {
          len_tree = r_offset;
          len_keys = row_offset - offset;
          tree = adj_v;
          keys = adj_local + offset;
          curr = gvid;
        }

        // data of next neighbour
        if (jj + 1 < row_offset) {
          gvid = LOCI2GI(adj_local[jj + 1]);
          dest_get = VERT2PROC(gvid);
          off_start = GJ2LOCJ(gvid);

          if (dest_get != myid) {
            // use empty buffer
            if ((jj + 1) % 2 == 0) {
              adj_v = adj_v_remote_prim;
            } else {
              adj_v = adj_v_remote_sec;
            }
            // read "position" of the adjacency 
#ifdef HAVE_CLAMPI
            gres = CMPI_Get(r_off, 2, MPI_UINT32_T, dest_get, off_start, 2, MPI_UINT32_T, win_col);
            if (gres != CL_HIT) {
              col_miss++;
              CMPI_Win_flush(dest_get, win_col);
            }
#else
            MMPI_GET(r_off, 2, MPI_UINT32_T, dest_get, off_start, 2, MPI_UINT32_T, win_col);
            MMPI_WIN_FLUSH(dest_get, win_col);
#endif

            // overlapped get, flush after computation
#ifdef HAVE_CLAMPI
            gres =
                CMPI_Get(adj_v, r_off[1] - r_off[0], MPI_UINT32_T, dest_get,
                         r_off[0], r_off[1] - r_off[0], MPI_UINT32_T, win_row);  // user-defined score: r_off[1] - r_off[0]
#else
            MMPI_GET(adj_v, r_off[1] - r_off[0], MPI_UINT32_T, dest_get,
                     r_off[0], r_off[1] - r_off[0], MPI_UINT32_T, win_row);
#endif
            nget++;
          } else {
            r_off[0] = col[off_start];
            r_off[1] = col[off_start + 1];

            adj_v = &row[r_off[0]];
            nlocal++;
          }
          r_offset = r_off[1] - r_off[0];
        }
        //  Compute LCC
        if (len_keys < 64) {
          for (vv = 0; vv < len_keys; vv++) {
            if (keys[vv] == curr)
              continue;
            if (bin_search(tree, 0, len_tree - 1, keys[vv])) {
              counter += 1;
            }
          }
        } else {
          // decide which method to use
          ratio = len_keys > (double)len_tree / (__builtin_clz(len_tree) - 1) ? 1 : 0;
          if (ratio) {
            j = 0;
#pragma omp parallel for schedule(static) firstprivate(j)
            for (vv = 0; vv < len_tree; vv++) {
              while (j < len_keys && keys[j] < tree[vv])
                j += 1;
              if (j < len_keys && tree[vv] == keys[j]) {
                local_counter += 1;
                j += 1;
              }
              reduction[tid] = local_counter;
            }
          } else {
#pragma omp parallel for schedule(static)
            for (vv = 0; vv < len_keys; vv++) {
              if (keys[vv] == curr)
                continue;
              if (bin_search(tree, 0, len_tree - 1, keys[vv]))
                local_counter += 1;
              reduction[tid] = local_counter;
            }
          }
        }
        // flush remote read of next neighbour
        if (dest_get != myid && jj < row_offset - 1) {
#ifdef HAVE_CLAMPI
          if (gres != CL_HIT) {
            CMPI_Win_flush(dest_get, win_row);
            row_miss++;
          }
#else
          MMPI_WIN_FLUSH(dest_get, win_row);
#endif
        }
      }  //end jj loop

      if (row_offset == 1 || row_offset == 0) {
        lcc = 0;
      } else {
        for (c = 0; c < nthreads; c++)
          counter += reduction[c];
        lcc_local_triangles += counter; // katric: triangles at vertex i (summed: 3 x the global count)
        lcc = (float)counter / (float)(row_offset * (row_offset - 1) / (1 + undirected));  // / (float)(row_offset * (row_offset - 1));
      }    
      
      output[i] += lcc;
    }  // end col_block loop
#ifdef HAVE_LIBLSB
    LSB_Set_Rparam_double("col_miss", (double)col_miss / nget);
    LSB_Set_Rparam_double("row_miss", (double)row_miss / nget);

    if (it >= WARMUP) {
      LSB_Rec(it);
    }
#endif

#ifdef HAVE_CLAMPI
    CMPI_Win_invalidate(win_col);
    CMPI_Win_invalidate(win_row);
    // reset CLaMPI
    set_clampi_params(index_size, index_size / 2);
    cl_reset(win_col);
    set_clampi_params(row_mem_size, row_ht_entries);
    cl_reset(win_row);
#endif

  }  // End WARM-UP + RUN loop

#ifdef HAVE_CLAMPI
  MMPI_WIN_UNLOCK_ALL(win_col.win);
  MMPI_WIN_UNLOCK_ALL(win_row.win);
  CMPI_Win_invalidate(win_col);
  CMPI_Win_invalidate(win_row);
  CMPI_Win_free(&win_col);
  CMPI_Win_free(&win_row);
  // free(row_stats);
  // free(col_stats);
#else
  MMPI_WIN_UNLOCK_ALL(win_col);
  MMPI_WIN_UNLOCK_ALL(win_row);
  MMPI_WIN_FREE(&win_col);
  MMPI_WIN_FREE(&win_row);
#endif
  freeMem(adj_v_remote_prim);
  freeMem(adj_v_remote_sec);
}
#endif  //END HAVE_SIMD

#ifndef HAVE_SIMD
static void lcc_func(LOCINT *col, LOCINT *row, float *output) {
  LOCINT i = 0;
  if (R == 1) {
    int dest_get;
    LOCINT jj = 0;
    LOCINT vv = 0;
    LOCINT vvv = 0;
    LOCINT counter = 0;
    LOCINT gvid = 0;
    LOCINT r_off[2] = {0, 0};
    LOCINT row_offset, off_start = 0;
    float lcc = 0;

#ifdef HAVE_CLAMPI
    CMPI_Win win_col;
    CMPI_Win win_row;
    CMPI_Win_create(col, col_bl * sizeof(LOCINT), sizeof(LOCINT), MPI_INFO_NULL,
                    Row_comm, &win_col);
    CMPI_Win_create(row, col[col_bl] * sizeof(LOCINT), sizeof(LOCINT),
                    MPI_INFO_NULL, Row_comm, &win_row);
    MMPI_WIN_LOCK_ALL(0, win_col.win);
    MMPI_WIN_LOCK_ALL(0, win_row.win);
#else
    MMPI_WIN win_col;
    MMPI_WIN win_row;
    MMPI_WIN_CREATE(col, col_bl * sizeof(LOCINT), sizeof(LOCINT), MPI_INFO_NULL,
                    Row_comm, &win_col);
    MMPI_WIN_CREATE(row, col[col_bl] * sizeof(LOCINT), sizeof(LOCINT),
                    MPI_INFO_NULL, Row_comm, &win_row);
    MMPI_WIN_LOCK_ALL(0, win_col);
    MMPI_WIN_LOCK_ALL(0, win_row);
#endif

    LOCINT *adj_v = (LOCINT *)Malloc(row_pp * sizeof(LOCINT));
    LOCINT *adj_local = (LOCINT *)Malloc(row_pp * sizeof(LOCINT));

    LOCINT nget = 0;
    LOCINT nlocal = 0;
#ifdef HAVE_LIBLSB
    LSB_Set_Rparam_int("rank", gmyid);
    LSB_Set_Rparam_int("csize", gntask);

#ifdef HAVE_CLAMPI
    LSB_Set_Rparam_string("type", "CLAMPI");
#else
    LSB_Set_Rparam_string("type", "MPI");
#endif

#endif

    int gres;
    int it;

    for (it = 0; it < RUNS + WARMUP; it++){
#ifdef HAVE_LIBLSB
      LSB_Res();
#endif
      for (i = 0; i < col_bl; i++) {

        row_offset = col[i + 1] - col[i];
        memcpy(adj_local, &row[col[i]], row_offset * sizeof(LOCINT));
        counter = 0;
        for (jj = 0; jj < row_offset; jj++) {
          gvid = LOCI2GI(row[col[i] + jj]); // offset gvid in proc dest_get is gvid % C
          dest_get = VERT2PROC(gvid);
          off_start = gvid % col_bl;
          // continue;
          if (dest_get != myid) {
#ifdef HAVE_CLAMPI
            gres = CMPI_Get(r_off, 2, MPI_UINT32_T, dest_get, off_start, 2,
                            MPI_UINT32_T, win_col);
            if (gres != CL_HIT)
              CMPI_Win_flush(dest_get, win_col);
#else
            MMPI_GET(r_off, 2, MPI_UINT32_T, dest_get, off_start, 2,
                     MPI_UINT32_T, win_col);
            MMPI_WIN_FLUSH(dest_get, win_col);
#endif

#ifdef HAVE_CLAMPI
            gres =
                CMPI_Get(adj_v, r_off[1] - r_off[0], MPI_UINT32_T, dest_get,
                         r_off[0], r_off[1] - r_off[0], MPI_UINT32_T, win_row);
            if (gres != CL_HIT)
              CMPI_Win_flush(dest_get, win_row);
#else
            MMPI_GET(adj_v, r_off[1] - r_off[0], MPI_UINT32_T, dest_get,
                     r_off[0], r_off[1] - r_off[0], MPI_UINT32_T, win_row);
            MMPI_WIN_FLUSH(dest_get, win_row);
#endif

            nget++;
          } else {
            r_off[0] = col[off_start];
            r_off[1] = col[off_start + 1];
            memcpy(adj_v, &row[r_off[0]],
                   (r_off[1] - r_off[0]) * sizeof(LOCINT));
            nlocal++;
          }
          // Compute LCC
          for (vv = 0; vv < r_off[1] - r_off[0]; vv++) {
            if (adj_v[vv] == LOCJ2GJ(i))
              continue;
            for (vvv = 0; vvv < row_offset; vvv++) {
              if (adj_v[vv] == adj_local[vvv]) {
                counter += 1;
              }
            }
          }
        }
        if (row_offset == 1 || row_offset == 0) {
          lcc = 0;
        } else {
          lcc = (float)counter / (float)(row_offset * (row_offset - 1));
        }

        output[i] = lcc;
      }
#ifdef HAVE_LIBLSB
      if (it > WARMUP)
        LSB_Rec(it);
#endif

#ifdef HAVE_CLAMPI
      CMPI_Win_invalidate(win_col);
      CMPI_Win_invalidate(win_row);
      //cl_flush(win_col);
      //cl_flush(win_row);
#endif
    }

    // fprintf(stdout,"%d %u %u %u\n", myid, col_bl, nget, nlocal);

#ifdef HAVE_CLAMPI
    MMPI_WIN_UNLOCK_ALL(win_col.win);
    MMPI_WIN_UNLOCK_ALL(win_row.win);
    //cl_flush(win_col);
    //cl_flush(win_row);
    CMPI_Win_invalidate(win_col);
    CMPI_Win_invalidate(win_row);

    CMPI_Win_free(&win_col);
    CMPI_Win_free(&win_row);
#else
    MMPI_WIN_UNLOCK_ALL(win_col);
    MMPI_WIN_UNLOCK_ALL(win_row);
    MMPI_WIN_FREE(&win_col);
    MMPI_WIN_FREE(&win_row);
#endif

    freeMem(adj_v);
    freeMem(adj_local);
  }
}
#endif


/*
 * katric: the library calls (lcc_api.h), replacing main(). They follow main()'s steps in order; what is left out is
 * reading/generating the graph, the option parsing, the output and debugging.
 */
void lcc_setup(uint64_t n, const lcc_options *options) {
  static int clampi_initialized = 0;

  MPI_Comm_rank(MPI_COMM_WORLD, &gmyid);
  MPI_Comm_size(MPI_COMM_WORLD, &gntask);
  lcc_cache_size = options->clampi_cache_size;
  heuristic = options->degree_reduction ? 1 : 0;
  lcc_trim_memory = options->trim_memory ? 1 : 0;
  lcc_apply_cache_sizes = options->apply_cache_sizes ? 1 : 0;
  undirected = 1;

  /* 1D as in the paper (-p 1xp): one mesh row, a block of N/p consecutive vertices (columns) per rank. LCC requires
   * N % (R * C) == 0, so N is rounded up (the added vertices are isolated). */
  R = 1;
  C = gntask;
  N = ((n + C - 1) / C) * C;
  if (N == 0)
    N = C;
  if (N > UINT32_MAX)
    prexit("LCC uses 32-bit vertex ids: N = %" PRIu64 " is too large.\n", N);
  ntask = R * C;

  MPI_Comm_split(MPI_COMM_WORLD, 0, gmyid, &MPI_COMM_CLUSTER);
  MPI_Comm_rank(MPI_COMM_CLUSTER, &myid);
  MPI_Comm_size(MPI_COMM_CLUSTER, &ntask);
  myrow = myid / C;
  mycol = myid % C;

  row_bl = N / (R * C); /* adjacency matrix rows per block:    N/(RC) */
  col_bl = N / C;       /* adjacency matrix columns per block: N/C */
  row_pp = N / R;       /* adjacency matrix rows per proc:     N/(RC)*C = N/R */

  /* main() split these after building the CSC; they do not depend on it */
  MPI_Comm_split(MPI_COMM_CLUSTER, myrow, mycol, &Row_comm);
  MPI_Comm_split(MPI_COMM_CLUSTER, mycol, myrow, &Col_comm);

#ifdef HAVE_CLAMPI
  if (!clampi_initialized) {
    cl_init();
    clampi_initialized = 1;
  }
  /* katric: lcc_options.mixed_hash, for the windows lcc_count() creates */
  cl_set_mixed_hash(options->mixed_hash);
#endif
#ifdef HAVE_SIMD
#pragma omp parallel
  {
#pragma omp single
    nthreads = omp_get_num_threads();
  }
#endif
}

void lcc_preprocess(uint64_t *edge, uint64_t nedges) {
  uint64_t *rem_edge = NULL;
  LOCINT rem_ed = 0;
  LOCINT *deg = NULL;
  uint64_t n, l;
  int s, t;

  if (nedges > INT_MAX)
    prexit("LCC counts local edges in an int: %" PRIu64 " edges on rank %d.\n", nedges, gmyid);
  ned = (int)nedges;

  if (heuristic != 0) {
    l = norm_graph(edge, ned, NULL);
    ned = l;
  }
  if (heuristic == 1) {
    /* DEGREE REDUCTION - Edge Based */
    ned = degree_reduction(myid, ntask, &edge, ned, &rem_edge, &rem_ed);
  }

  /* 2-D PARTITIONING */
  if (ntask > 1)
    ned = part_graph(myid, ntask, &edge, ned, 2);
  if (ntask > 1)
    rem_ed = part_graph(myid, ntask, &rem_edge, rem_ed, 2);
#ifndef _LARGE_LVERTS_NUM
  if ((uint64_t)ned > UINT32_MAX)
    prexit("Too many vertices assigned to me. Change LOCINT\n");
#endif
  for (n = 0; n < (uint64_t)ned; n++) {
    if (EDGE2PROC(edge[2 * n], edge[2 * n + 1]) != myid)
      break;
  }
  s = (n != (uint64_t)ned);
  MPI_Allreduce(&s, &t, 1, MPI_INT, MPI_LOR, MPI_COMM_CLUSTER);
  if (t)
    prexit("Error in 2D decomposition.\n");

  /* Normalize graph: remove loops and duplicate edges; also calculates degrees */
  /* katric: deg is never read (and norm_graph only ever increments the entry of the first edge's head) */
  if (!lcc_trim_memory)
    deg = (LOCINT *)Malloc(row_pp * sizeof(*deg));
  l = norm_graph(edge, ned, deg);
  ned = l;

  /* get total number of remaining edges. katric: main() passed &ned, an int, as MPI_UINT64_T (read 8 bytes) */
  {
    uint64_t local_ed = (uint64_t)ned;
    MPI_Allreduce(&local_ed, &nglobal_ed, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
  }
  if (4 == sizeof(LOCINT)) {
    if (!verify_32bit_fit(edge, ned))
      MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }

  build_csc(edge, ned, &lcc_col, &lcc_row);
  freeMem(edge);
  freeMem(deg);
  freeMem(rem_edge);

  lcc_degree = (LOCINT *)Malloc(col_bl * sizeof(*lcc_degree));
  /* katric: reach is never read; with trim_memory it is left out, with its allreduce */
  if (!lcc_trim_memory)
    reach = (LOCINT *)Malloc(row_pp * sizeof(*reach));
  lcc_dist = (float *)Malloc(col_bl * sizeof(float)); /* Local Cluster Coef... Store in scan mode */
  if (heuristic == 1) {
    MPI_Allreduce(MPI_IN_PLACE, &rem_ed, 1, LOCINT_MPI, MPI_SUM, MPI_COMM_CLUSTER);
    if (!lcc_trim_memory)
      MPI_Allreduce(MPI_IN_PLACE, reach, row_pp, MPI_INT, MPI_SUM, Row_comm);
  }

  /* katric: the kernel gets whole neighbourhoods of remote vertices, so its receive buffers need the global maximum
   * degree, not N entries */
  if (lcc_trim_memory) {
    LOCINT v;
    lcc_max_degree = 0;
    for (v = 0; v < col_bl; v++)
      lcc_max_degree = MAX(lcc_max_degree, lcc_col[v + 1] - lcc_col[v]);
    MPI_Allreduce(MPI_IN_PLACE, &lcc_max_degree, 1, LOCINT_MPI, MPI_MAX, MPI_COMM_CLUSTER);
  }
}

uint64_t lcc_count(void) {
  uint64_t triangles = 0;
  lcc_local_triangles = 0;
#ifdef HAVE_SIMD
  lcc_func_bin_simd(lcc_col, lcc_row, lcc_dist);
#else
  prexit("katric: lcc_count() needs the SIMD version (HAVE_SIMD), as in the paper.\n");
#endif
  MPI_Allreduce(&lcc_local_triangles, &triangles, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
  return triangles / 3;
}

void lcc_free(void) {
  freeMem(lcc_col);
  freeMem(lcc_row);
  freeMem(lcc_degree);
  freeMem(reach);
  freeMem(lcc_dist);
  lcc_col = lcc_row = lcc_degree = reach = NULL;
  lcc_dist = NULL;
  MPI_Comm_free(&Row_comm);
  MPI_Comm_free(&Col_comm);
  MPI_Comm_free(&MPI_COMM_CLUSTER);
}

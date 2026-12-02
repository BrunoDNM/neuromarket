/* A small CPU kernel shared by likelihood evaluation and forward simulations. */
#include <stddef.h>
#include <math.h>

enum { Q_LEARNING, EVL, PVL_DELTA, PVL_DECAY, AMVL };

typedef struct {
    double value[4];
    double surprise;
    int previous;
} State;

static void choice_policy(int model, const double *p, const State *s, size_t t,
                          double *logits, double *probability, double *log_normalizer)
{
    double beta = p[1];
    if (model == EVL)
        beta = pow((t + 1) / 10.0, p[1]);

    double largest = -INFINITY;
    for (int deck = 0; deck < 4; ++deck) {
        logits[deck] = beta * s->value[deck];
        if (model == AMVL && deck == s->previous)
            logits[deck] += p[6];
        largest = fmax(largest, logits[deck]);
    }

    double total = 0.0;
    for (int deck = 0; deck < 4; ++deck) {
        probability[deck] = exp(logits[deck] - largest);
        total += probability[deck];
    }
    for (int deck = 0; deck < 4; ++deck)
        probability[deck] /= total;
    *log_normalizer = largest + log(total);
}

static void observe(int model, const double *p, State *s, int deck, double gain, double loss)
{
    double utility = gain - loss;
    if (model == EVL) {
        utility = p[2] * gain - (1.0 - p[2]) * loss;
    } else if (model == PVL_DELTA || model == PVL_DECAY) {
        utility = utility >= 0.0 ? pow(utility, p[3]) : -p[2] * pow(-utility, p[3]);
    } else if (model == AMVL && utility < 0.0) {
        utility *= p[2];
    }

    if (model == PVL_DECAY) {
        for (int k = 0; k < 4; ++k)
            s->value[k] *= p[0];
        s->value[deck] += utility;
        return;
    }

    double error = utility - s->value[deck];
    double rate = p[0];
    if (model == AMVL) {
        double decay = 1.0 - (1.0 - p[3]) * (1.0 - p[4] * s->surprise);
        for (int k = 0; k < 4; ++k)
            if (k != deck)
                s->value[k] *= 1.0 - decay;
        rate += (1.0 - rate) * p[5] * s->surprise;
        double magnitude = fabs(error);
        s->surprise = 0.8 * s->surprise + 0.2 * magnitude / (1.0 + magnitude);
        s->previous = deck;
    }
    s->value[deck] += rate * error;
}

double rollout(int model, size_t length, size_t n, const double *p, const unsigned char *a,
               const double *g, const double *l, double *out)
{
    double nll = 0.0;
    for (size_t start = 0; start < n; start += length) {
        State state = {{0.0, 0.0, 0.0, 0.0}, 0.0, -1};
        for (size_t t = 0; t < length; ++t) {
            size_t i = start + t;
            double logits[4], prob[4], log_normalizer;
            int deck = a[i];
            choice_policy(model, p, &state, t, logits, prob, &log_normalizer);
            nll += log_normalizer - logits[deck];
            if (out)
                for (int j = 0; j < 4; ++j)
                    out[4 * i + j] = prob[j];
            observe(model, p, &state, deck, g[i], l[i]);
        }
    }
    return nll;
}

void simulate(int model, size_t n, const double *p, const double *g, const double *l,
              const double *u, unsigned char *choices)
{
    State state = {{0.0, 0.0, 0.0, 0.0}, 0.0, -1};
    size_t draws[4] = {0, 0, 0, 0};
    for (size_t t = 0; t < n; ++t) {
        double logits[4], prob[4], log_normalizer;
        choice_policy(model, p, &state, t, logits, prob, &log_normalizer);
        int deck = 0;
        double cumulative = prob[0];
        while (deck < 3 && u[t] >= cumulative)
            cumulative += prob[++deck];
        choices[t] = (unsigned char)deck;
        size_t i = n * deck + draws[deck]++;
        observe(model, p, &state, deck, g[i], l[i]);
    }
}

// tune.cpp
//
// Generate, compile and benchmark shader variants for the FMA tests
// (fp16 packed, fp32, fp64) and the memory tests (copy, read, write).
//
// For each selected target the tuner:
//   1. generates a grid of GLSL variants in a temp directory,
//   2. compiles them with glslc,
//   3. runs each variant with the existing benchmark binaries
//      (fp16_benchmark / mem_benchmark) using the same warm-up (repeats)
//      protocol, repeating the whole grid `rounds` times in shuffled order,
//   4. prints a ranked table of best / median numbers per variant.
//
// The repository shaders are never modified; generated .comp/.spv files live
// in a temp directory (pass --keep to keep it).
//
// Build (no -lvulkan needed: this program only drives the other programs):
//   g++ -O2 -std=c++17 tune.cpp -o tune
//
// Examples:
//   ./tune 0                                     # all targets on GPU 0
//   ./tune 0 --target fp16                       # fp16 packed only (old tune.py)
//   ./tune 3 --target fp32,mem                   # a subset
//   ./tune 0 --target fp16 --grid 32:8:256,48:16:256,64:8:256
//   ./tune 0 --target mem --mem-grid 128:4096,256:4096,512:2048
//   ./tune 0 --constants two                     # old 0.999/0.001 operands
//
// FMA grid entries are ACC:UNROLL:LOCAL. ACC is the number of independent
// accumulators, so fmasPerIteration = 2*ACC for fp16 (packed f16vec2) and
// ACC for fp32/fp64 (scalar). UNROLL must divide --iterations.
// Memory grid entries are LOCAL:WORKGROUPS; the shader is regenerated with
// the matching local_size_x and the buffer size comes from --buffer-mb.

#include <sys/select.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <filesystem>
#include <fstream>
#include <random>
#include <regex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

[[noreturn]]
static void die(const std::string& message)
{
    std::fprintf(stderr, "tune: %s\n", message.c_str());
    std::exit(2);
}

static void usage()
{
    std::printf(
        "Usage: tune <gpuIndex> [options]\n"
        "\n"
        "Generate, compile and benchmark shader variants for the FMA tests\n"
        "(fp16 packed, fp32, fp64) and the memory tests (copy, read, write),\n"
        "using the same warm-up (repeats) protocol as the benchmark binaries.\n"
        "Generated variants live in a temp directory; the repository shaders\n"
        "are never modified.\n"
        "\n"
        "Options:\n"
        "  --target LIST    comma-separated subset of fp16,fp32,fp64,mem\n"
        "                   (default: all four, in that order)\n"
        "  --rounds N       repeat the whole grid N times, shuffled (default 2)\n"
        "  --repeats N      back-to-back dispatches per measurement (default 6)\n"
        "  --workgroups N   workgroups per FMA dispatch (default 4096)\n"
        "  --iterations N   loop iterations per FMA dispatch (default 4096)\n"
        "  --grid SPEC      FMA variants, comma-separated ACC:UNROLL:LOCAL\n"
        "                   (default 32:8:256,32:8:512,32:16:256,48:8:256,64:8:256)\n"
        "  --mem-grid SPEC  memory variants, comma-separated LOCAL:WORKGROUPS\n"
        "                   (default 64:8192,128:4096,256:4096,512:2048,1024:1024)\n"
        "  --buffer-mb N    memory buffer size in MB, x 2 allocated (default 2048)\n"
        "  --constants C    FMA operands: inline = 0.5/0.5 (default), two = 0.999/0.001\n"
        "  --glslc PATH     shader compiler to use (default glslc)\n"
        "  --keep           keep the temp directory with the generated shaders\n"
        "  --help           this text\n");
}

struct Options
{
    int gpu = 0;
    bool wantFp16 = true;
    bool wantFp32 = true;
    bool wantFp64 = true;
    bool wantMem = true;
    int rounds = 2;
    int repeats = 6;
    int workgroups = 4096;
    int iterations = 4096;
    std::string grid = "32:8:256,32:8:512,32:16:256,48:8:256,64:8:256";
    std::string memGrid = "64:8192,128:4096,256:4096,512:2048,1024:1024";
    int bufferMB = 2048;
    std::string constants = "inline";
    std::string glslc = "glslc";
    bool keep = false;
};

static int toInt(const std::string& what, const std::string& text)
{
    try
    {
        size_t pos = 0;
        int value = std::stoi(text, &pos);
        if (pos != text.size())
            die(std::string(what) + " is not a plain integer: '" + text + "'");
        return value;
    }
    catch (const std::exception&)
    {
        die(std::string(what) + " is not a number: '" + text + "'");
    }
}

static std::vector<std::string> split(const std::string& text, char separator)
{
    std::vector<std::string> parts;
    std::string current;
    for (char c : text)
    {
        if (c == separator)
        {
            if (!current.empty())
                parts.push_back(current);
            current.clear();
        }
        else
            current += c;
    }
    if (!current.empty())
        parts.push_back(current);
    return parts;
}

static Options parseArgs(int argc, char** argv)
{
    Options o;

    if (argc < 2 || std::string(argv[1]) == "--help" ||
        std::string(argv[1]) == "-h")
    {
        usage();
        if (argc < 2)
            die("missing GPU index");
        std::exit(0);
    }

    o.gpu = toInt("gpuIndex", argv[1]);

    for (int i = 2; i < argc; i++)
    {
        std::string option = argv[i];

        auto value = [&]() -> std::string
        {
            if (i + 1 >= argc)
                die(option + " needs a value");
            return argv[++i];
        };

        if (option == "--help" || option == "-h")
        {
            usage();
            std::exit(0);
        }
        else if (option == "--target")
        {
            o.wantFp16 = o.wantFp32 = o.wantFp64 = o.wantMem = false;

            for (std::string token : split(value(), ','))
            {
                if (token == "fp16") o.wantFp16 = true;
                else if (token == "fp32") o.wantFp32 = true;
                else if (token == "fp64") o.wantFp64 = true;
                else if (token == "mem") o.wantMem = true;
                else die("unknown target '" + token +
                         "' (choose from fp16, fp32, fp64, mem)");
            }

            if (!o.wantFp16 && !o.wantFp32 && !o.wantFp64 && !o.wantMem)
                die("--target needs at least one of fp16, fp32, fp64, mem");
        }
        else if (option == "--rounds") o.rounds = toInt("--rounds", value());
        else if (option == "--repeats") o.repeats = toInt("--repeats", value());
        else if (option == "--workgroups") o.workgroups = toInt("--workgroups", value());
        else if (option == "--iterations") o.iterations = toInt("--iterations", value());
        else if (option == "--grid") o.grid = value();
        else if (option == "--mem-grid") o.memGrid = value();
        else if (option == "--buffer-mb") o.bufferMB = toInt("--buffer-mb", value());
        else if (option == "--constants") o.constants = value();
        else if (option == "--glslc") o.glslc = value();
        else if (option == "--keep") o.keep = true;
        else die("unknown option '" + option + "' (try --help)");
    }

    if (o.rounds < 1) die("--rounds must be >= 1");
    if (o.repeats < 1) die("--repeats must be >= 1");
    if (o.workgroups < 1) die("--workgroups must be >= 1");
    if (o.iterations < 1) die("--iterations must be >= 1");
    if (o.bufferMB < 1) die("--buffer-mb must be >= 1");
    if (o.constants != "inline" && o.constants != "two")
        die("--constants must be 'inline' or 'two'");

    return o;
}

// ---------------------------------------------------------------------------
// Process runner: fork/exec the child, capture stdout and stderr separately,
// enforce a timeout.
// ---------------------------------------------------------------------------

struct CommandResult
{
    int status = -1;
    bool timedOut = false;
    std::string stdoutText;
    std::string stderrText;
};

static CommandResult runCommand(const std::vector<std::string>& argv, int timeoutMs)
{
    CommandResult result;

    int outPipe[2], errPipe[2];

    if (pipe(outPipe) != 0 || pipe(errPipe) != 0)
        die("pipe() failed");

    pid_t pid = fork();

    if (pid < 0)
        die("fork() failed");

    if (pid == 0)
    {
        close(outPipe[0]);
        close(errPipe[0]);
        dup2(outPipe[1], STDOUT_FILENO);
        dup2(errPipe[1], STDERR_FILENO);
        close(outPipe[1]);
        close(errPipe[1]);

        std::vector<const char*> args;
        for (const std::string& a : argv)
            args.push_back(a.c_str());
        args.push_back(nullptr);

        // The strings outlive the call, so the const_cast is safe.
        execvp(argv[0].c_str(), const_cast<char* const*>(args.data()));
        _exit(127);
    }

    close(outPipe[1]);
    close(errPipe[1]);

    auto deadline = std::chrono::steady_clock::now() +
                    std::chrono::milliseconds(timeoutMs);

    bool outOpen = true, errOpen = true;

    while (outOpen || errOpen)
    {
        fd_set fds;
        FD_ZERO(&fds);
        int maxFd = -1;

        if (outOpen) { FD_SET(outPipe[0], &fds); maxFd = outPipe[0]; }
        if (errOpen) { FD_SET(errPipe[0], &fds); maxFd = std::max(maxFd, errPipe[0]); }

        auto now = std::chrono::steady_clock::now();
        auto remaining = deadline - now;

        struct timeval tv;

        if (remaining <= std::chrono::milliseconds(0))
        {
            tv.tv_sec = 0;
            tv.tv_usec = 0;
        }
        else
        {
            auto us = std::chrono::duration_cast<std::chrono::microseconds>(remaining);
            tv.tv_sec = static_cast<long>(us.count() / 1000000);
            tv.tv_usec = static_cast<long>(us.count() % 1000000);
        }

        int ready = select(maxFd + 1, &fds, nullptr, nullptr, &tv);

        if (ready < 0)
        {
            if (errno == EINTR)
                continue;
            break;
        }

        if (ready == 0)
        {
            // Timed out: kill the child, then drain whatever is left.
            result.timedOut = true;
            kill(pid, SIGKILL);
            continue;
        }

        char buf[8192];

        if (outOpen && FD_ISSET(outPipe[0], &fds))
        {
            ssize_t n = read(outPipe[0], buf, sizeof(buf));
            if (n <= 0)
                outOpen = false;
            else
                result.stdoutText.append(buf, static_cast<size_t>(n));
        }

        if (errOpen && FD_ISSET(errPipe[0], &fds))
        {
            ssize_t n = read(errPipe[0], buf, sizeof(buf));
            if (n <= 0)
                errOpen = false;
            else
                result.stderrText.append(buf, static_cast<size_t>(n));
        }
    }

    close(outPipe[0]);
    close(errPipe[0]);

    int status = 0;

    while (waitpid(pid, &status, 0) < 0)
    {
        if (errno != EINTR)
            break;
    }

    if (result.timedOut)
        result.status = -1;
    else if (WIFEXITED(status))
        result.status = WEXITSTATUS(status);

    return result;
}

// ---------------------------------------------------------------------------
// Filesystem helpers.
// ---------------------------------------------------------------------------

static std::string exeDir()
{
    char buf[4096];
    ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);

    if (n <= 0)
        return ".";

    buf[n] = '\0';
    std::string path(buf);
    size_t slash = path.find_last_of('/');
    return slash == std::string::npos ? "." : path.substr(0, slash);
}

static fs::path makeTempDir(const std::string& prefix)
{
    std::string templatePath =
        fs::temp_directory_path().string() + "/" + prefix + "XXXXXX";
    std::vector<char> buffer(templatePath.begin(), templatePath.end());
    buffer.push_back('\0');

    char* dir = mkdtemp(buffer.data());

    if (dir == nullptr)
        die("mkdtemp failed: " + templatePath);

    return dir;
}

static std::string readSource(const fs::path& path)
{
    std::ifstream in(path);

    if (!in)
        die("could not open " + path.string());

    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

// Replace the number in "layout(local_size_x = N) in;" with newLocal.
static std::string withLocalSize(const std::string& source, int newLocal)
{
    size_t pos = source.find("local_size_x = ");

    if (pos == std::string::npos)
        die("no local_size_x in shader source");

    pos += std::strlen("local_size_x = ");
    size_t end = pos;

    while (end < source.size() && std::isdigit(static_cast<unsigned char>(source[end])))
        end++;

    if (end == pos)
        die("no number after 'local_size_x =' in shader source");

    std::string result = source;
    result.replace(pos, end - pos, std::to_string(newLocal));
    return result;
}

// ---------------------------------------------------------------------------
// Shader generation.
// ---------------------------------------------------------------------------

static std::string fmt3(double value)
{
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.3f", value);
    return buf;
}

enum class FmaType
{
    Fp16,
    Fp32,
    Fp64
};

static const char* fmaTypeName(FmaType type)
{
    switch (type)
    {
    case FmaType::Fp16: return "f16vec2";
    case FmaType::Fp32: return "float";
    case FmaType::Fp64: return "double";
    }
    return "?";
}

// Same structure as fp16_packed.comp / fp32_opt.comp: ACC independent
// accumulators, UNROLL FMAs per accumulator per loop step, inline-constant
// operands when --constants inline. The fp16 variant uses packed f16vec2
// (2 FLOP lanes per FMA), fp32/fp64 use scalars.
static std::string makeFmaShader(FmaType type, int acc, int unroll, int local,
                                 const std::string& mult, const std::string& add)
{
    const char* T = fmaTypeName(type);
    std::ostringstream s;

    s << "#version 450\n";

    if (type == FmaType::Fp16)
        s << "#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require\n";

    s << "\n";
    s << "layout(local_size_x = " << local << ") in;\n";
    s << "\n";
    s << "layout(set = 0, binding = 0, std430) buffer Results {\n";
    s << "\tfloat result[];\n";
    s << "};\n";
    s << "\n";
    s << "layout(push_constant) uniform Parameters {\n";
    s << "\tuint iterations;\n";
    s << "} params;\n";
    s << "\n";
    s << "void main()\n";
    s << "{\n";
    s << "\tuint id = gl_GlobalInvocationID.x;\n";
    s << "\n";

    for (int i = 0; i < acc; i++)
    {
        double x = 0.100 + (i % 20) * 0.037;

        if (type == FmaType::Fp16)
        {
            double y = 0.200 + (i % 20) * 0.041;
            s << "\t" << T << " acc" << i << " = " << T << "("
              << fmt3(x) << ", " << fmt3(y) << ");\n";
        }
        else
        {
            s << "\t" << T << " acc" << i << " = " << fmt3(x) << ";\n";
        }
    }

    s << "\n";
    s << "\t" << T << " multiplier = " << T << "(" << mult << ");\n";
    s << "\t" << T << " addition = " << T << "(" << add << ");\n";
    s << "\n";
    s << "\tfor (uint iter = 0; iter < params.iterations; iter += "
      << unroll << ")\n";
    s << "\t{\n";

    for (int u = 0; u < unroll; u++)
        for (int i = 0; i < acc; i++)
            s << "\t\tacc" << i << " = fma(acc" << i << ", multiplier, addition);\n";

    s << "\t}\n";
    s << "\n";

    std::string sumExpr;

    for (int i = 0; i < acc; i++)
        sumExpr += (i ? std::string(" + ") : std::string()) +
                   "acc" + std::to_string(i);

    if (type == FmaType::Fp16)
    {
        s << "\t" << T << " sum = " << sumExpr << ";\n";
        s << "\tresult[id] = float(sum.x + sum.y);\n";
    }
    else if (type == FmaType::Fp32)
    {
        s << "\tresult[id] = " << sumExpr << ";\n";
    }
    else
    {
        s << "\tresult[id] = float(" << sumExpr << ");\n";
    }

    s << "}\n";
    return s.str();
}

// Compile one generated variant with the shader compiler.
static fs::path buildShader(const Options& o, const fs::path& tmpdir,
                            const std::string& name, const std::string& source)
{
    fs::path glsl = tmpdir / (name + ".comp");
    fs::path spv = tmpdir / (name + ".spv");

    {
        std::ofstream out(glsl);

        if (!out)
            die("could not write " + glsl.string());

        out << source;
    }

    CommandResult result =
        runCommand({o.glslc, glsl.string(), "-o", spv.string()}, 120000);

    if (result.timedOut)
        die("glslc timed out for " + name);

    if (result.status != 0)
        die("glslc failed for " + name + ":\n" + result.stderrText);

    return spv;
}

// ---------------------------------------------------------------------------
// Benchmark output parsing.
// ---------------------------------------------------------------------------

static bool parseStats(const std::string& out, double& best, double& median,
                       double& mean)
{
    static const std::regex bestRe(
        R"re(Best / median / mean: ([0-9.]+) / ([0-9.]+) / ([0-9.]+))re");
    static const std::regex singleRe(
        R"re((?:Performance|Bandwidth): ([0-9.]+) (?:TFLOPS|GB/s))re");
    std::smatch m;

    if (std::regex_search(out, m, bestRe))
    {
        best = std::stod(m[1]);
        median = std::stod(m[2]);
        mean = std::stod(m[3]);
        return true;
    }

    if (std::regex_search(out, m, singleRe))
    {
        best = median = mean = std::stod(m[1]);
        return true;
    }

    return false;
}

// ---------------------------------------------------------------------------
// The sweep: run every variant `rounds` times (shuffled order per round),
// track best / median across rounds, print a ranked table.
// ---------------------------------------------------------------------------

struct Variant
{
    std::string name;
    std::vector<std::string> args;   // full argv after the benchmark binary
    std::string spv;                 // for the re-run command in the report
};

struct TargetResult
{
    std::string target;
    std::string unit;
    std::string bestName;
    std::string bestSpv;
    std::string bestCommand;
    double best = 0.0;
    double median = 0.0;
    bool ok = false;
};

static std::string f3(double value)
{
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.3f", value);
    return buf;
}

static TargetResult sweep(const Options& o, const std::string& target,
                          const std::string& unit, const fs::path& benchmarkBin,
                          const std::vector<Variant>& variants)
{
    std::cout << "\n=== " << target << " ===\n";
    std::cout << variants.size() << " variants, " << o.rounds << " rounds, "
              << o.repeats << " repeats, " << unit << "\n";

    std::unordered_map<std::string, double> best;
    std::unordered_map<std::string, std::vector<double>> medians;

    for (const Variant& v : variants)
        best[v.name] = 0.0;

    std::mt19937 rng(1234);   // same fixed seed as tune.py used

    for (int rnd = 0; rnd < o.rounds; rnd++)
    {
        std::vector<Variant> order = variants;
        std::shuffle(order.begin(), order.end(), rng);

        for (const Variant& v : order)
        {
            std::vector<std::string> argv = {benchmarkBin.string()};
            argv.insert(argv.end(), v.args.begin(), v.args.end());

            CommandResult result = runCommand(argv, 300000);

            if (result.timedOut)
            {
                std::cout << "  " << v.name << ": ERROR timed out\n";
                continue;
            }

            if (result.status != 0)
            {
                std::string err = result.stderrText;

                while (!err.empty() &&
                       (err.back() == '\n' || err.back() == '\r' ||
                        err.back() == ' '))
                    err.pop_back();

                // Report only the last line of stderr (the actual error).
                size_t nl = err.rfind('\n');

                if (nl != std::string::npos)
                    err = err.substr(nl + 1);

                if (err.empty())
                    err = "benchmark failed";

                std::cout << "  " << v.name << ": ERROR " << err << "\n";
                continue;
            }

            double b, m, mean;

            if (!parseStats(result.stdoutText, b, m, mean))
            {
                if (result.stdoutText.find("does not support") != std::string::npos)
                    std::cout << "  " << v.name
                              << ": skipped (GPU lacks the feature)\n";
                else
                    std::cout << "  " << v.name
                              << ": ERROR could not parse benchmark output\n";
                continue;
            }

            best[v.name] = std::max(best[v.name], b);
            medians[v.name].push_back(m);

            std::cout << "  " << v.name << ": best " << f3(b)
                      << "  median " << f3(m) << " " << unit << "\n";
        }

        std::cout << "  round " << rnd + 1 << "/" << o.rounds << " done\n";
    }

    std::vector<const Variant*> ranked;

    for (const Variant& v : variants)
        if (best[v.name] > 0.0)
            ranked.push_back(&v);

    std::sort(ranked.begin(), ranked.end(),
              [&best](const Variant* a, const Variant* b)
              { return best[a->name] > best[b->name]; });

    std::cout << "\n=== ranked by best " << unit << " ===\n";
    std::cout << std::left << std::setw(24) << "variant"
              << std::right << std::setw(10) << "best"
              << std::setw(10) << "median" << "\n";

    TargetResult tr;
    tr.target = target;
    tr.unit = unit;

    for (const Variant* v : ranked)
    {
        std::vector<double> values = medians[v->name];
        std::sort(values.begin(), values.end());
        double median = values.empty() ? 0.0 : values[values.size() / 2];

        std::cout << std::left << std::setw(24) << v->name
                  << std::right << std::fixed << std::setprecision(3)
                  << std::setw(10) << best[v->name]
                  << std::setw(10) << median << "\n";

        if (!tr.ok)
        {
            tr.ok = true;
            tr.bestName = v->name;
            tr.best = best[v->name];
            tr.median = median;

            // Copy the winner's .spv/.comp to stable names so the re-run
            // command below keeps working after the temp dir is deleted.
            // (With --keep the temp dir survives anyway; this is redundant.)
            std::string id = target;

            for (char& c : id)
                if (c == ' ')
                    c = '-';

            fs::path stableSpv =
                fs::temp_directory_path() / ("tune-best-" + id + ".spv");
            fs::path stableComp =
                fs::temp_directory_path() / ("tune-best-" + id + ".comp");
            fs::path srcSpv(v->spv);
            fs::path srcComp = srcSpv;
            srcComp.replace_extension(".comp");
            std::string spvForCommand = v->spv;

            try
            {
                fs::copy_file(srcSpv, stableSpv,
                              fs::copy_options::overwrite_existing);
                fs::copy_file(srcComp, stableComp,
                              fs::copy_options::overwrite_existing);
                spvForCommand = stableSpv.string();
            }
            catch (const std::exception&)
            {
                // Fall back to the temp-dir path; the command may stop
                // working once the temp dir is removed.
            }

            tr.bestSpv = spvForCommand;
            tr.bestCommand = benchmarkBin.filename().string() + " " +
                             v->args[0] + " " + spvForCommand + " " +
                             v->args[2] + " " + v->args[3] + " " +
                             v->args[4] + " " + v->args[5] + " " + v->args[6];
        }
    }

    if (!tr.ok)
        std::cout << "(no variants completed)\n";

    return tr;
}

// ---------------------------------------------------------------------------
// Targets.
// ---------------------------------------------------------------------------

struct FmaGrid
{
    int acc;
    int unroll;
    int local;
};

static std::vector<FmaGrid> parseFmaGrid(const std::string& spec, int iterations)
{
    std::vector<FmaGrid> grid;

    for (const std::string& item : split(spec, ','))
    {
        std::vector<std::string> parts = split(item, ':');

        if (parts.size() != 3)
            die(std::string("--grid entry '") + item + "' must be ACC:UNROLL:LOCAL");

        int acc = toInt("ACC", parts[0]);
        int unroll = toInt("UNROLL", parts[1]);
        int local = toInt("LOCAL", parts[2]);

        if (acc < 1 || unroll < 1 || local < 1)
            die(std::string("--grid entry '") + item +
                "' must have ACC, UNROLL and LOCAL >= 1");

        if (local > 1024)
            die(std::string("--grid entry '") + item +
                "' has LOCAL > 1024, above any GPU's maxComputeWorkgroupSize");

        if (iterations % unroll != 0)
            die("UNROLL " + std::to_string(unroll) +
                " does not divide --iterations " + std::to_string(iterations));

        grid.push_back({acc, unroll, local});
    }

    if (grid.empty())
        die("--grid is empty");

    return grid;
}

static TargetResult runFmaTarget(const Options& o, const fs::path& bin,
                                 FmaType type, const std::string& target,
                                 const std::string& label)
{
    std::vector<FmaGrid> grid = parseFmaGrid(o.grid, o.iterations);

    const std::string mult = o.constants == "inline" ? "0.5" : "0.999";
    const std::string add = o.constants == "inline" ? "0.5" : "0.001";

    fs::path tmpdir = makeTempDir("tune-" + target + "-");

    std::vector<Variant> variants;
    variants.reserve(grid.size());

    for (const FmaGrid& g : grid)
    {
        std::string name = "a" + std::to_string(g.acc) + "_u" +
                           std::to_string(g.unroll) + "_l" +
                           std::to_string(g.local);

        std::string source =
            makeFmaShader(type, g.acc, g.unroll, g.local, mult, add);

        fs::path spv = buildShader(o, tmpdir, name, source);

        // fmasPerIteration: 2*ACC for packed fp16, ACC for scalar fp32/fp64.
        int fmas = (type == FmaType::Fp16) ? 2 * g.acc : g.acc;

        variants.push_back({
            name,
            {std::to_string(o.gpu), spv.string(), std::to_string(fmas),
             std::to_string(g.local), std::to_string(o.workgroups),
             std::to_string(o.iterations), std::to_string(o.repeats)},
            spv.string()});
    }

    std::cout << "\n" << label << ": SPIR-V in " << tmpdir.string() << "\n";

    TargetResult tr = sweep(o, target, "TFLOPS", bin, variants);

    if (o.keep)
        std::cout << "kept variants in " << tmpdir.string() << "\n";
    else
        fs::remove_all(tmpdir);

    return tr;
}

struct MemGrid
{
    int local;
    int workgroups;
};

static std::vector<MemGrid> parseMemGrid(const std::string& spec)
{
    std::vector<MemGrid> grid;

    for (const std::string& item : split(spec, ','))
    {
        std::vector<std::string> parts = split(item, ':');

        if (parts.size() != 2)
            die(std::string("--mem-grid entry '") + item +
                "' must be LOCAL:WORKGROUPS");

        int local = toInt("LOCAL", parts[0]);
        int workgroups = toInt("WORKGROUPS", parts[1]);

        if (local < 1 || workgroups < 1)
            die(std::string("--mem-grid entry '") + item +
                "' must have LOCAL and WORKGROUPS >= 1");

        if (local > 1024)
            die(std::string("--mem-grid entry '") + item +
                "' has LOCAL > 1024, above any GPU's maxComputeWorkgroupSize");

        grid.push_back({local, workgroups});
    }

    if (grid.empty())
        die("--mem-grid is empty");

    return grid;
}

static std::vector<TargetResult> runMemTarget(const Options& o,
                                              const fs::path& bin,
                                              const fs::path& sourceDir)
{
    std::vector<MemGrid> grid = parseMemGrid(o.memGrid);

    static const char* modes[3] = {"copy", "read", "write"};

    fs::path tmpdir = makeTempDir("mem-tune-");

    // One shader per (mode, local); the workgroup count is a runtime
    // argument, so variants sharing a local size share a .spv.
    std::unordered_map<std::string, std::string> shaderCache;

    std::vector<TargetResult> results;

    // One ranked table per mode: copy, read and write move different byte
    // counts per dispatch, so their GB/s numbers are only comparable within
    // a mode.
    for (const char* mode : modes)
    {
        std::vector<Variant> variants;
        variants.reserve(grid.size());

        for (const MemGrid& g : grid)
        {
            std::string key = std::string(mode) + "_" + std::to_string(g.local);
            std::string spvPath;

            if (shaderCache.count(key) == 0)
            {
                fs::path src = sourceDir / (std::string("mem_") + mode + ".comp");
                std::string source =
                    withLocalSize(readSource(src), g.local);
                std::string name = std::string("mem_") + mode + "_l" +
                                   std::to_string(g.local);
                spvPath = buildShader(o, tmpdir, name, source).string();
                shaderCache[key] = spvPath;
            }

            spvPath = shaderCache[key];

            variants.push_back({
                "l" + std::to_string(g.local) +
                    "_w" + std::to_string(g.workgroups),
                {std::to_string(o.gpu), spvPath, mode,
                 std::to_string(o.bufferMB), std::to_string(g.local),
                 std::to_string(g.workgroups), std::to_string(o.repeats)},
                spvPath});
        }

        std::cout << "\nmem " << mode << ": SPIR-V in "
                  << tmpdir.string() << "\n";

        TargetResult tr =
            sweep(o, std::string("mem ") + mode, "GB/s", bin, variants);
        tr.target = std::string("mem-") + mode;
        results.push_back(tr);
    }

    if (o.keep)
        std::cout << "kept variants in " << tmpdir.string() << "\n";
    else
        fs::remove_all(tmpdir);

    return results;
}

// ---------------------------------------------------------------------------

int main(int argc, char** argv)
{
    Options o = parseArgs(argc, argv);

    fs::path here = exeDir();
    fs::path fp16Bin = here / "fp16_benchmark";
    fs::path memBin = here / "mem_benchmark";

    bool needFma = o.wantFp16 || o.wantFp32 || o.wantFp64;

    if (needFma && !fs::exists(fp16Bin))
        die("fp16_benchmark not found next to tune; build it with: "
            "g++ -O2 -std=c++17 fp16_benchmark.cpp -lvulkan -o fp16_benchmark");

    if (o.wantMem && !fs::exists(memBin))
        die("mem_benchmark not found next to tune; build it with: "
            "g++ -O2 -std=c++17 mem_benchmark.cpp -lvulkan -o mem_benchmark");

    for (const char* source : {"mem_copy.comp", "mem_read.comp", "mem_write.comp"})
    {
        if (o.wantMem && !fs::exists(here / source))
            die(std::string("mem shader source '") + source +
                "' not found next to tune");
    }

    // Fail early if the shader compiler is missing.
    {
        CommandResult probe = runCommand({o.glslc, "--version"}, 10000);

        if (probe.timedOut || probe.status != 0)
            die("shader compiler '" + o.glslc +
                "' not found or not runnable (install glslc)");
    }

    std::vector<TargetResult> results;

    if (o.wantFp16)
        results.push_back(runFmaTarget(o, fp16Bin, FmaType::Fp16, "fp16",
                                       "fp16 packed (f16vec2 FMA)"));

    if (o.wantFp32)
        results.push_back(runFmaTarget(o, fp16Bin, FmaType::Fp32, "fp32",
                                       "fp32 (float FMA)"));

    if (o.wantFp64)
        results.push_back(runFmaTarget(o, fp16Bin, FmaType::Fp64, "fp64",
                                       "fp64 (double FMA)"));

    if (o.wantMem)
    {
        for (TargetResult r : runMemTarget(o, memBin, here))
            results.push_back(r);
    }

    std::cout << "\n=== best per target ===\n";

    bool anyOk = false;

    for (const TargetResult& r : results)
    {
        if (r.ok)
            anyOk = true;

        if (!r.ok)
        {
            std::cout << std::left << std::setw(10) << r.target
                      << "  (no results)\n";
            continue;
        }

        std::cout << std::left << std::setw(10) << r.target << "  "
                  << std::setw(24) << r.bestName << "  "
                  << std::right << std::fixed << std::setprecision(3)
                  << r.best << " " << r.unit
                  << "   median " << r.median << "\n";
        std::cout << std::setw(10) << " " << std::setw(24) << ""
                  << "  " << r.bestCommand << "\n";
    }

    // Exit non-zero only if not a single variant produced a number; a
    // partially completed sweep still reports what it measured.
    return anyOk ? 0 : 1;
}

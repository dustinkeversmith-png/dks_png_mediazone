#include "graph_optimizer.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace captions::detail {
namespace {
[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("Encoder graph rewrite: " + what); }

// ---- protobuf wire format ---------------------------------------------------
struct Field { int number = 0, wire = 0; std::uint64_t value = 0; std::string_view bytes, whole; };

struct Reader {
    std::string_view data;
    size_t at = 0;
    std::uint64_t varint() {
        std::uint64_t v = 0;
        for (int shift = 0; shift < 64; shift += 7) {
            if (at >= data.size()) fail("truncated file");
            const auto b = static_cast<unsigned char>(data[at++]);
            v |= static_cast<std::uint64_t>(b & 127U) << shift;
            if (!(b & 128U)) return v;
        }
        fail("bad varint");
    }
    bool next(Field& f) {
        if (at >= data.size()) return false;
        const size_t start = at;
        const auto key = varint();
        f = {};
        f.number = static_cast<int>(key >> 3);
        f.wire = static_cast<int>(key & 7);
        size_t n = 0;
        if (f.wire == 0) f.value = varint();
        else if (f.wire == 1) n = 8;
        else if (f.wire == 5) n = 4;
        else if (f.wire == 2) n = static_cast<size_t>(varint());
        else fail("unsupported wire type");
        if (n > data.size() - at) fail("truncated file");
        f.bytes = data.substr(at, n);
        at += n;
        f.whole = data.substr(start, at - start);
        return true;
    }
};
void put_varint(std::string& out, std::uint64_t v) {
    while (v >= 128) { out += static_cast<char>(v | 128U); v >>= 7; }
    out += static_cast<char>(v);
}
void put_int(std::string& out, int number, std::uint64_t v) {
    put_varint(out, static_cast<std::uint64_t>(number) << 3);
    put_varint(out, v);
}
void put_bytes(std::string& out, int number, std::string_view v) {
    put_varint(out, static_cast<std::uint64_t>(number) << 3 | 2U);
    put_varint(out, v.size());
    out.append(v);
}

// ---- the parts of ONNX this rewrite touches -----------------------------------
enum Type { kFloat = 1, kUint8 = 2, kInt8 = 3, kInt64 = 7 };

struct Tensor {
    int type = 0;
    std::vector<std::int64_t> dims;
    std::string_view raw;                 // little-endian elements
    std::shared_ptr<std::string> owned;   // storage of raw when it is not the input file
    // An integer tensor standing for the float weights (q - zero) * scale.
    bool quantized = false;
    float scale = 1.F;
    int zero = 0;
    enum class Packing { none, bits, rows } packing = Packing::none;  // how pack_fastconformer() stores it

    size_t size() const {
        size_t n = 1;
        for (auto d : dims) n *= static_cast<size_t>(d);
        return n;
    }
    template <class T> T at(size_t i) const { T v; std::memcpy(&v, raw.data() + i * sizeof(T), sizeof(T)); return v; }
    std::vector<float> floats() const {
        std::vector<float> out(size());
        if (type == kFloat && raw.size() == out.size() * 4) std::memcpy(out.data(), raw.data(), raw.size());
        else if (quantized && raw.size() == out.size())
            for (size_t i = 0; i < out.size(); ++i)
                out[i] = static_cast<float>((type == kUint8 ? static_cast<int>(at<std::uint8_t>(i))
                                                            : static_cast<int>(at<std::int8_t>(i))) - zero) * scale;
        else fail("unexpected weight type");
        return out;
    }
};
template <class T> Tensor make_tensor(int type, std::vector<std::int64_t> dims, const std::vector<T>& values) {
    Tensor t;
    t.type = type;
    t.dims = std::move(dims);
    t.owned = std::make_shared<std::string>(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(T));
    t.raw = *t.owned;
    return t;
}

struct Node {
    std::string op, name, domain;
    std::vector<std::string> in, out;
    std::map<std::string, std::string> attributes;  // name -> serialized AttributeProto
    bool dead = false;
    void ints(const std::string& key, const std::vector<std::int64_t>& values) {
        std::string a;
        put_bytes(a, 1, key);
        for (auto v : values) put_int(a, 8, static_cast<std::uint64_t>(v));
        put_int(a, 20, 7);
        attributes[key] = a;
    }
    void integer(const std::string& key, std::int64_t value) {
        std::string a;
        put_bytes(a, 1, key);
        put_int(a, 3, static_cast<std::uint64_t>(value));
        put_int(a, 20, 2);
        attributes[key] = a;
    }
    std::int64_t get_integer(const std::string& key, std::int64_t fallback) const {
        const auto it = attributes.find(key);
        if (it == attributes.end()) return fallback;
        Reader r{it->second};
        for (Field f; r.next(f);) if (f.number == 3) return static_cast<std::int64_t>(f.value);
        return fallback;
    }
};

Tensor parse_tensor(std::string_view bytes, std::string& name) {
    Tensor t;
    auto text = std::make_shared<std::string>();  // values stored in typed fields instead of raw_data
    std::vector<std::uint64_t> integers;
    auto collect = [](const Field& f, std::vector<std::uint64_t>& to) {
        if (f.wire == 0) { to.push_back(f.value); return; }
        Reader packed{f.bytes};
        while (packed.at < packed.data.size()) to.push_back(packed.varint());
    };
    std::vector<std::uint64_t> dims;
    Reader r{bytes};
    for (Field f; r.next(f);) switch (f.number) {
        case 1: collect(f, dims); break;
        case 2: t.type = static_cast<int>(f.value); break;
        case 4: text->append(f.bytes); break;  // float_data, packed or not: the same bytes
        case 5: case 7: collect(f, integers); break;
        case 8: name = std::string(f.bytes); break;
        case 9: t.raw = f.bytes; break;
        case 13: case 14: if (f.number == 13 || f.value) fail("external weights are not supported"); break;
        default: break;
    }
    for (auto d : dims) t.dims.push_back(static_cast<std::int64_t>(d));
    if (t.raw.empty()) {
        const size_t width = t.type == kInt64 ? 8 : t.type == kUint8 || t.type == kInt8 ? 1 : 4;
        for (auto v : integers) text->append(reinterpret_cast<const char*>(&v), width);
        t.owned = text;
        t.raw = *text;
    }
    return t;
}
// Packed tensors keep their type and shape and hold the packed bytes as
// raw_data, marked by doc_string (field 12).
constexpr std::string_view kBitsMark = "captions:s5", kRowsMark = "captions:rows8", kPackMark = "captions:pack";
static_assert(kPackBits == 5);

// Signed kPackBits-bit integers, least significant bits first.
std::string pack_bits(std::string_view s8) {
    std::string out;
    out.reserve(s8.size() * kPackBits / 8 + 8);
    std::uint64_t buffer = 0;
    int held = 0;
    for (char v : s8) {
        buffer |= (static_cast<std::uint64_t>(static_cast<unsigned char>(v)) & ((1U << kPackBits) - 1)) << held;
        for (held += kPackBits; held >= 8; held -= 8, buffer >>= 8) out += static_cast<char>(buffer & 255U);
    }
    if (held) out += static_cast<char>(buffer & 255U);
    return out;
}
std::string unpack_bits(std::string_view packed, size_t count) {
    if (packed.size() != (count * kPackBits + 7) / 8) fail("damaged packed weights");
    std::string out(count, '\0');
    // Eight 5-bit values per five bytes.
    for (size_t i = 0, at = 0; i < count; i += 8, at += kPackBits) {
        std::uint64_t word = 0;
        std::memcpy(&word, packed.data() + at, std::min<size_t>(8, packed.size() - at));
        for (size_t j = 0; j < std::min<size_t>(8, count - i); ++j) {
            const int v = static_cast<int>(word >> (j * kPackBits) & 31U);
            out[i + j] = static_cast<char>((v ^ 16) - 16);
        }
    }
    return out;
}
// Floats as one scale per row (last axis) followed by 8-bit values.
std::string pack_rows(const Tensor& t) {
    const auto f = t.floats();
    const auto width = static_cast<size_t>(t.dims.back()), rows = f.size() / width;
    std::string out(rows * 4 + f.size(), '\0');
    for (size_t r = 0; r < rows; ++r) {
        float peak = 1e-9F;
        for (size_t i = 0; i < width; ++i) peak = std::max(peak, std::abs(f[r * width + i]));
        const float scale = peak / 127.F;
        std::memcpy(out.data() + r * 4, &scale, 4);
        for (size_t i = 0; i < width; ++i)
            out[rows * 4 + r * width + i] = static_cast<char>(std::clamp(std::lround(f[r * width + i] / scale), -127L, 127L));
    }
    return out;
}
std::string unpack_rows(std::string_view packed, size_t count, size_t width) {
    const size_t rows = width ? count / width : 0;
    if (!rows || packed.size() != rows * 4 + count) fail("damaged packed table");
    std::string out(count * 4, '\0');
    for (size_t r = 0; r < rows; ++r) {
        float scale;
        std::memcpy(&scale, packed.data() + r * 4, 4);
        for (size_t i = 0; i < width; ++i) {
            const float v = scale * static_cast<float>(static_cast<std::int8_t>(packed[rows * 4 + r * width + i]));
            std::memcpy(out.data() + (r * width + i) * 4, &v, 4);
        }
    }
    return out;
}
std::string serialize(const Tensor& t, const std::string& name) {
    std::string out;
    for (auto d : t.dims) put_int(out, 1, static_cast<std::uint64_t>(d));
    if (t.packing != Tensor::Packing::none) {
        const bool bits = t.packing == Tensor::Packing::bits;
        put_int(out, 2, static_cast<std::uint64_t>(t.type));
        put_bytes(out, 8, name);
        put_bytes(out, 9, bits ? pack_bits(t.raw) : pack_rows(t));
        put_bytes(out, 12, bits ? kBitsMark : kRowsMark);
        return out;
    }
    if (t.quantized) {
        const auto values = t.floats();
        put_int(out, 2, kFloat);
        put_bytes(out, 8, name);
        put_bytes(out, 9, {reinterpret_cast<const char*>(values.data()), values.size() * 4});
        return out;
    }
    put_int(out, 2, static_cast<std::uint64_t>(t.type));
    put_bytes(out, 8, name);
    put_bytes(out, 9, t.raw);
    return out;
}

struct Rewriter {
    bool pack = false;
    std::string file;
    std::vector<std::string_view> model_fields, graph_fields;  // copied through unchanged
    std::vector<std::string> graph_inputs, graph_outputs;
    std::vector<std::unique_ptr<Node>> nodes;
    std::unordered_map<std::string, Tensor> tensors;  // initializers and Constant nodes
    std::unordered_map<std::string, Node*> producer;
    std::unordered_map<std::string, std::vector<Node*>> consumers;

    // ---- parse ----
    void parse(const std::filesystem::path& path) {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in) fail("cannot open " + path.string());
        file.resize(static_cast<size_t>(in.tellg()));
        in.seekg(0);
        in.read(file.data(), static_cast<std::streamsize>(file.size()));
        if (!in) fail("cannot read " + path.string());
        std::string_view graph;
        Reader r{file};
        for (Field f; r.next(f);) { if (f.number == 7) graph = f.bytes; else model_fields.push_back(f.whole); }
        Reader g{graph};
        for (Field f; g.next(f);) {
            if (f.number == 1) parse_node(f.bytes);
            else if (f.number == 5) { std::string name; auto t = parse_tensor(f.bytes, name); tensors.emplace(name, std::move(t)); }
            else if (f.number == 13 || f.number == 14) continue;  // stale shape and quantization annotations
            else {
                if (f.number == 11 || f.number == 12) {
                    Reader v{f.bytes};
                    for (Field n; v.next(n);) if (n.number == 1) (f.number == 11 ? graph_inputs : graph_outputs).emplace_back(n.bytes);
                }
                graph_fields.push_back(f.whole);
            }
        }
    }
    void parse_node(std::string_view bytes) {
        auto n = std::make_unique<Node>();
        std::string_view value;
        Reader r{bytes};
        for (Field f; r.next(f);) switch (f.number) {
            case 1: n->in.emplace_back(f.bytes); break;
            case 2: n->out.emplace_back(f.bytes); break;
            case 3: n->name = f.bytes; break;
            case 4: n->op = f.bytes; break;
            case 7: n->domain = f.bytes; break;
            case 5: {
                Reader a{f.bytes};
                std::string key;
                for (Field x; a.next(x);) { if (x.number == 1) key = x.bytes; if (x.number == 5) value = x.bytes; }
                n->attributes[key] = std::string(f.bytes);
                break;
            }
            default: break;
        }
        if (n->op == "Constant" && !value.empty()) {
            std::string ignored;
            tensors.emplace(n->out.at(0), parse_tensor(value, ignored));
        } else nodes.push_back(std::move(n));
    }

    // ---- graph helpers ----
    void link() {
        std::erase_if(nodes, [](const auto& n) { return n->dead; });
        producer.clear();
        consumers.clear();
        for (auto& n : nodes) {
            for (auto& o : n->out) producer[o] = n.get();
            for (auto& i : n->in) consumers[i].push_back(n.get());
        }
    }
    const Tensor* tensor(const std::string& name) const {
        const auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }
    const Tensor& need(const std::string& name) const {
        const auto* t = tensor(name);
        if (!t) fail("expected a constant: " + name);
        return *t;
    }
    Node& made_by(const std::string& value, const char* op) const {
        const auto it = producer.find(value);
        if (it == producer.end() || it->second->op != op) fail("expected " + std::string(op) + " before " + value);
        return *it->second;
    }
    Node& used_by(const std::string& value, const char* op) const {
        const auto it = consumers.find(value);
        if (it == consumers.end() || it->second.size() != 1 || it->second[0]->op != op)
            fail("expected one " + std::string(op) + " after " + value);
        return *it->second[0];
    }
    // The operand of a two-input node that is not `known`.
    static const std::string& other(const Node& n, const std::string& known) {
        if (n.in.size() != 2) fail("expected two operands: " + n.name);
        return n.in[0] == known ? n.in[1] : n.in[0];
    }
    Node& add(const std::string& op, const std::string& name, std::vector<std::string> in, std::vector<std::string> out) {
        auto n = std::make_unique<Node>();
        n->op = op; n->name = name; n->in = std::move(in); n->out = std::move(out);
        nodes.push_back(std::move(n));
        return *nodes.back();
    }
    std::vector<Node*> select(const std::string& op, const char* in_name = "") const {
        std::vector<Node*> out;
        for (auto& n : nodes) if (!n->dead && n->op == op && n->name.find(in_name) != std::string::npos) out.push_back(n.get());
        return out;
    }

    // ---- passes ----
    // DynamicQuantizeLinear + MatMulInteger/ConvInteger + Cast + Mul -> MatMul/Conv.
    void dequantize() {
        link();
        for (const char* op : {"MatMulInteger", "ConvInteger"})
            for (Node* n : select(op)) {
                Node& input = made_by(n->in.at(0), "DynamicQuantizeLinear");
                Node& cast = used_by(n->out[0], "Cast");
                Node& scaled = used_by(cast.out[0], "Mul");
                Node& scales = made_by(other(scaled, cast.out[0]), "Mul");
                const auto* s = tensor(scales.in[0]);
                if (!s) s = &need(scales.in[1]);
                auto weight = need(n->in[1]);
                if (s->type != kFloat || s->size() != 1) fail("expected per-tensor weight scales");
                weight.quantized = true;
                weight.scale = s->at<float>(0);
                if (n->in.size() > 3) {
                    const auto& z = need(n->in[3]);
                    if (z.size() != 1) fail("expected per-tensor zero points");
                    weight.zero = z.type == kUint8 ? static_cast<int>(z.at<std::uint8_t>(0)) : static_cast<int>(z.at<std::int8_t>(0));
                }
                tensors[n->in[1] + ".f"] = weight;
                n->op = n->op == "ConvInteger" ? "Conv" : "MatMul";
                n->in = {input.in[0], n->in[1] + ".f"};
                n->out = scaled.out;
                cast.dead = scaled.dead = true;
            }
    }
    // Where(mask, constant, x) and x * mask, with a mask computed only from the
    // length and the tensor shapes, are identities for an unpadded segment.
    void remove_masks() {
        link();
        sort();
        std::unordered_set<std::string> audio{graph_inputs.at(0)}, length{graph_inputs.at(1)};
        std::unordered_map<std::string, std::string> renamed;
        int removed = 0;
        for (auto& p : nodes) {
            Node& n = *p;
            for (auto& i : n.in) if (const auto it = renamed.find(i); it != renamed.end()) i = it->second;
            auto is = [&](const auto& set, size_t i) { return i < n.in.size() && set.count(n.in[i]) > 0; };
            bool any_audio = false, any_length = false;
            for (size_t i = 0; i < n.in.size(); ++i) { any_audio |= is(audio, i); any_length |= is(length, i); }
            const std::string* through = nullptr;
            if (n.op == "Where" && is(length, 0) && !is(audio, 1) && is(audio, 2)) through = &n.in[2];
            if (n.op == "Mul" && is(audio, 0) && is(length, 1)) through = &n.in[0];
            if (n.op == "Mul" && is(audio, 1) && is(length, 0)) through = &n.in[1];
            if (through) { renamed[n.out[0]] = *through; n.dead = true; ++removed; continue; }
            if (n.op == "Shape") any_length = any_audio || any_length, any_audio = false;
            if (any_audio) audio.insert(n.out.begin(), n.out.end());
            else if (any_length) length.insert(n.out.begin(), n.out.end());
        }
        if (!removed) fail("no length masks found");
        for (const auto& o : graph_outputs) if (renamed.count(o)) fail("a mask feeds the output");
    }
    // linear_pos(table[start:end]) reshaped to [1, heads, d, 2T-1]: project the
    // whole table once, then slice the result.
    void fold_positions() {
        link();
        Node* slice = nullptr;
        for (Node* n : select("Slice", "pos_enc")) if (const auto* t = tensor(n->in.at(0)); t && t->dims.size() == 3) slice = n;
        if (!slice || slice->in.size() < 4 || need(slice->in[3]).at<std::int64_t>(0) != 1) fail("positional table not found");
        const Tensor& table = need(slice->in[0]);
        const std::int64_t rows = table.dims[1], width = table.dims[2], L = kMaxEncoderFrames;
        const std::int64_t first = (rows - 1) / 2 - L + 1, kept = 2 * L - 1;
        if (first < 0) fail("positional table too short");
        const auto values = table.floats();
        tensors["captions.pos_first"] = make_tensor<std::int64_t>(kInt64, {1}, {first});
        tensors["captions.pos_axis"] = make_tensor<std::int64_t>(kInt64, {1}, {3});
        add("Sub", "captions.pos_begin", {slice->in[1], "captions.pos_first"}, {"captions.pos_begin"});
        add("Sub", "captions.pos_end", {slice->in[2], "captions.pos_first"}, {"captions.pos_end"});
        int layers = 0;
        for (Node* n : consumers[slice->out[0]]) {
            if (n->op != "MatMul") continue;
            Node& reshape = used_by(n->out[0], "Reshape");
            Node& transpose = used_by(reshape.out[0], "Transpose");
            const Tensor& weight = need(n->in[1]);
            if (weight.dims != std::vector<std::int64_t>{width, width}) fail("unexpected linear_pos shape");
            const auto& target = made_by(reshape.in[1], "Concat");  // [batch, -1, heads, d]
            const std::int64_t heads = need(target.in.at(2)).at<std::int64_t>(0), d = need(target.in.at(3)).at<std::int64_t>(0);
            if (heads < 1 || d < 1 || heads * d != width) fail("unexpected attention shape");
            const auto w = weight.floats();
            const auto N = static_cast<size_t>(width), K = static_cast<size_t>(kept);
            std::vector<float> projected(K * N), row(N);
            for (size_t t = 0; t < K; ++t) {
                std::fill(row.begin(), row.end(), 0.F);
                const float* x = values.data() + (static_cast<size_t>(first) + t) * N;
                for (size_t i = 0; i < N; ++i) for (size_t j = 0; j < N; ++j) row[j] += x[i] * w[i * N + j];
                for (size_t j = 0; j < N; ++j) projected[j * K + t] = row[j];  // [heads * d, 2L-1]
            }
            auto& folded = tensors[n->name + ".table"] = make_tensor(kFloat, {1, heads, d, kept}, projected);
            if (pack) folded.packing = Tensor::Packing::rows;
            add("Slice", n->name + ".slice", {n->name + ".table", "captions.pos_begin", "captions.pos_end", "captions.pos_axis"},
                transpose.out);
            n->dead = reshape.dead = transpose.dead = true;
            ++layers;
        }
        if (!layers) fail("no positional projections found");
    }
    // The bias of an exported quantized convolution: Add(conv, Reshape(bias)).
    // A float export keeps it as the convolution's third input.
    std::string take_bias(Node& conv, std::string& output, std::int64_t channels) {
        output = conv.out[0];
        std::string bias;
        if (conv.in.size() > 2 && !conv.in[2].empty()) bias = conv.in[2];
        else {
            Node& sum = used_by(conv.out[0], "Add");
            bias = made_by(other(sum, conv.out[0]), "Reshape").in[0];
            output = sum.out[0];
            sum.dead = true;
        }
        if (need(bias).dims != std::vector<std::int64_t>{channels}) fail("unexpected bias shape");
        return bias;
    }
    void convolutions() {
        link();
        int count = 0;
        for (Node* n : select("Conv", "/layers.")) {
            const auto weight = need(n->in[1]);
            if (weight.dims.size() != 3) fail("expected 1-D convolutions");
            const std::int64_t C = weight.dims[0], I = weight.dims[1], K = weight.dims[2];
            std::string output;
            n->dead = true;
            if (K == 1 && n->get_integer("group", 1) == 1) {
                const std::string bias = take_bias(*n, output, C);
                const auto w = weight.floats();
                std::vector<float> t(w.size());
                for (std::int64_t c = 0; c < C; ++c) for (std::int64_t i = 0; i < I; ++i)
                    t[static_cast<size_t>(i * C + c)] = w[static_cast<size_t>(c * I + i)];
                const std::string name = n->in[1] + ".linear", raw = n->out[0] + ".linear";
                tensors[name] = make_tensor(kFloat, {I, C}, t);
                if (n->name.find("pointwise_conv1") != std::string::npos) {
                    // Transpose, conv, GLU -> MatMul, GLU, Transpose.
                    Node& to_channels = made_by(n->in[0], "Transpose");
                    Node& split = used_by(output, "Split");
                    Node& gate = used_by(split.out.at(1), "Sigmoid");
                    Node& glu = used_by(gate.out[0], "Mul");
                    split.integer("axis", 2);
                    const std::string result = glu.out[0], input = to_channels.in[0];
                    glu.out[0] = result + ".last";
                    to_channels.dead = true;
                    add("MatMul", n->name + ".linear", {input, name}, {raw});
                    add("Add", n->name + ".bias", {raw, bias}, {output});
                    add("Transpose", n->name + ".first", {result + ".last"}, {result}).ints("perm", {0, 2, 1});
                } else {
                    Node& to_time = used_by(output, "Transpose");
                    const std::string input = n->in[0], result = to_time.out[0];
                    to_time.dead = true;
                    add("Transpose", n->name + ".last", {input}, {input + ".last"}).ints("perm", {0, 2, 1});
                    add("MatMul", n->name + ".linear", {input + ".last", name}, {raw});
                    add("Add", n->name + ".bias", {raw, bias}, {result});
                }
            } else if (I == 1 && n->get_integer("group", 1) == C && K % 2 == 1) {
                const std::string bias = take_bias(*n, output, C);
                Node& pad = made_by(n->in[0], "Pad");  // (K - 1) / 2 zeros on both sides
                pad.dead = true;
                Tensor w = weight;
                w.dims = {C, 1, 1, K};
                tensors[n->in[1] + ".2d"] = w;
                tensors["captions.height"] = make_tensor<std::int64_t>(kInt64, {1}, {2});
                add("Unsqueeze", n->name + ".4d", {pad.in[0], "captions.height"}, {output + ".in4d"});
                Node& conv = add("Conv", n->name + ".2d", {output + ".in4d", n->in[1] + ".2d", bias}, {output + ".4d"});
                conv.integer("group", C);
                conv.ints("kernel_shape", {1, K});
                conv.ints("pads", {0, (K - 1) / 2, 0, (K - 1) / 2});
                add("Squeeze", n->name + ".3d", {output + ".4d", "captions.height"}, {output});
            } else fail("unexpected convolution " + n->name);
            ++count;
        }
        if (!count) fail("no convolution modules found");
    }
    // MatMul(x, W) -> dynamic U8 activations times S8 weights with a scale per
    // column. 7 bits: AVX2's vpmaddubsw saturates on 8-bit pairs. Packed
    // files use fewer, with each column's range clipped where that lowers its
    // squared error.
    void quantize() {
        link();
        const int limit = pack ? (1 << (kPackBits - 1)) - 1 : 63;
        for (Node* n : select("MatMul")) {
            const auto* weight = n->in.size() == 2 ? tensor(n->in[1]) : nullptr;
            if (!weight || weight->dims.size() != 2) continue;
            const std::string x = n->in[0], w = n->in[1], out = n->out[0];
            const auto I = static_cast<size_t>(weight->dims[0]), O = static_cast<size_t>(weight->dims[1]);
            if (!tensors.count(w + ".s8")) {
                const auto f = weight->floats();
                std::vector<float> scale(O, 1e-9F);
                for (size_t i = 0; i < I; ++i) for (size_t o = 0; o < O; ++o) scale[o] = std::max(scale[o], std::abs(f[i * O + o]));
                for (auto& s : scale) s /= static_cast<float>(limit);
                if (pack) {
                    const auto widest = scale;
                    std::vector<float> best(O, std::numeric_limits<float>::max()), error(O);
                    for (const float clip : {1.F, 0.9F, 0.8F, 0.7F, 0.6F}) {
                        std::fill(error.begin(), error.end(), 0.F);
                        for (size_t i = 0; i < I; ++i) for (size_t o = 0; o < O; ++o) {
                            const float s = widest[o] * clip, v = f[i * O + o];
                            const float r = std::clamp(std::nearbyint(v / s), static_cast<float>(-limit), static_cast<float>(limit)) * s - v;
                            error[o] += r * r;
                        }
                        for (size_t o = 0; o < O; ++o) if (error[o] < best[o]) { best[o] = error[o]; scale[o] = widest[o] * clip; }
                    }
                }
                std::vector<std::int8_t> q(I * O);
                for (size_t i = 0; i < I; ++i) for (size_t o = 0; o < O; ++o)
                    q[i * O + o] = static_cast<std::int8_t>(std::clamp(std::lround(f[i * O + o] / scale[o]), -long{limit}, long{limit}));
                const auto IO = std::vector<std::int64_t>{static_cast<std::int64_t>(I), static_cast<std::int64_t>(O)};
                auto& stored = tensors[w + ".s8"] = make_tensor(kInt8, IO, q);
                if (pack) stored.packing = Tensor::Packing::bits;
                tensors[w + ".scale"] = make_tensor(kFloat, {IO[1]}, scale);
                tensors[w + ".zero"] = make_tensor(kInt8, {IO[1]}, std::vector<std::int8_t>(O, 0));
            }
            const std::string q = x + ".u8";
            if (!producer.count(q))
                producer[q] = &add("DynamicQuantizeLinear", q, {x}, {q, q + ".scale", q + ".zero"});
            const std::string name = n->name + ".int";
            n->dead = true;
            add("MatMulInteger", name, {q, w + ".s8", q + ".zero", w + ".zero"}, {name});
            add("Cast", name + ".cast", {name}, {name + ".f"}).integer("to", kFloat);
            add("Mul", name + ".scales", {q + ".scale", w + ".scale"}, {name + ".scales"});
            add("Mul", name + ".mul", {name + ".f", name + ".scales"}, {out});
        }
    }

    // ---- finish ----
    // Keeps what the outputs need, in topological order.
    void sort() {
        link();
        std::vector<std::unique_ptr<Node>> ordered;
        std::unordered_map<Node*, std::unique_ptr<Node>*> slot;
        for (auto& n : nodes) slot[n.get()] = &n;
        std::unordered_map<Node*, int> state;  // 1 = in progress, 2 = done
        std::vector<std::pair<Node*, size_t>> stack;
        for (const auto& o : graph_outputs) {
            if (!producer.count(o)) fail("output lost: " + o);
            if (state[producer[o]] == 0) { stack.push_back({producer[o], 0}); state[producer[o]] = 1; }
            while (!stack.empty()) {
                auto& [n, i] = stack.back();
                if (i == n->in.size()) {
                    state[n] = 2;
                    ordered.push_back(std::move(*slot[n]));
                    stack.pop_back();
                    continue;
                }
                const auto& name = n->in[i++];
                const auto it = producer.find(name);
                if (it == producer.end()) {
                    if (!name.empty() && !tensors.count(name) &&
                        std::find(graph_inputs.begin(), graph_inputs.end(), name) == graph_inputs.end())
                        fail("undefined value " + name);
                    continue;
                }
                Node* p = it->second;
                if (state[p] == 1) fail("cycle at " + p->name);
                if (state[p] == 0) { state[p] = 1; stack.push_back({p, 0}); }
            }
        }
        nodes = std::move(ordered);
        link();
    }
    std::string serialize_model() {
        sort();
        std::string graph;
        std::unordered_set<std::string> written;
        for (auto& n : nodes) {
            std::string b;
            for (auto& i : n->in) put_bytes(b, 1, i);
            for (auto& o : n->out) put_bytes(b, 2, o);
            put_bytes(b, 3, n->name);
            put_bytes(b, 4, n->op);
            for (auto& [key, a] : n->attributes) put_bytes(b, 5, a);
            if (!n->domain.empty()) put_bytes(b, 7, n->domain);
            put_bytes(graph, 1, b);
        }
        for (auto f : graph_fields) graph.append(f);
        for (auto& n : nodes) for (auto& i : n->in)
            if (const auto* t = tensor(i); t && written.insert(i).second) put_bytes(graph, 5, serialize(*t, i));
        std::string model;
        model.reserve(graph.size() + 4096);
        for (auto f : model_fields) model.append(f);
        put_bytes(model, 7, graph);
        return model;
    }
};
std::string rewrite(const std::filesystem::path& model, bool pack) {
    Rewriter r;
    r.pack = pack;
    r.parse(model);
    if (r.graph_inputs.size() != 2 || r.graph_outputs.empty()) fail("expected (audio_signal, length) inputs");
    r.dequantize();
    r.remove_masks();
    r.fold_positions();
    r.convolutions();
    r.quantize();
    return r.serialize_model();
}
} // namespace

std::string optimize_fastconformer(const std::filesystem::path& model) { return rewrite(model, false); }
std::string pack_fastconformer(const std::filesystem::path& model) { return rewrite(model, true); }

namespace {
std::string read_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) fail("cannot open " + path.string());
    std::string file(static_cast<size_t>(in.tellg()), '\0');
    in.seekg(0);
    if (!in.read(file.data(), static_cast<std::streamsize>(file.size()))) fail("cannot read " + path.string());
    return file;
}
// An initializer as stored: views into the file.
struct Stored {
    std::string_view name, mark, raw, bytes;
    std::vector<std::int64_t> dims;
    explicit Stored(std::string_view b) : bytes(b) {
        Reader t{b};
        for (Field x; t.next(x);) {
            if (x.number == 1) dims.push_back(static_cast<std::int64_t>(x.value));
            if (x.number == 8) name = x.bytes;
            if (x.number == 9) raw = x.bytes;
            if (x.number == 12) mark = x.bytes;
        }
    }
    bool packed() const { return mark == kBitsMark || mark == kRowsMark; }
    // The tensor with other data and mark.
    std::string with(std::string_view data, std::string_view new_mark) const {
        std::string out;
        Reader t{bytes};
        for (Field x; t.next(x);) if (x.number != 9 && x.number != 12) out.append(x.whole);
        if (!data.empty()) put_bytes(out, 9, data);
        if (!new_mark.empty()) put_bytes(out, 12, new_mark);
        return out;
    }
    std::string unpacked() const {
        size_t count = 1;
        for (auto d : dims) count *= static_cast<size_t>(d);
        return with(mark == kBitsMark ? unpack_bits(raw, count) : unpack_rows(raw, count, static_cast<size_t>(dims.back())), {});
    }
};
template <class F> void each_graph_field(std::string_view model, F&& visit, std::string* other = nullptr) {
    Reader r{model};
    for (Field f; r.next(f);) {
        if (f.number != 7) { if (other) other->append(f.whole); continue; }
        Reader g{f.bytes};
        for (Field item; g.next(item);) visit(item);
    }
}
std::unordered_map<std::string_view, Stored> packed_tensors(std::string_view pack) {
    std::unordered_map<std::string_view, Stored> out;
    each_graph_field(pack, [&](const Field& f) {
        if (f.number != 5) return;
        Stored s(f.bytes);
        if (s.packed()) out.emplace(s.name, s);
    });
    if (out.empty()) fail("not a packed encoder");
    return out;
}
} // namespace

std::string unpack_encoder(const std::filesystem::path& pack, const std::filesystem::path& skeleton) {
    const std::string file = read_file(pack), base = skeleton.empty() ? std::string() : read_file(skeleton);
    const auto tensors = packed_tensors(file);
    // Fields copied as they are, or tensors to unpack (spread over the cores).
    struct Part { std::string_view whole; const Stored* source = nullptr; std::string data; };
    std::vector<Part> parts;
    std::string model;
    each_graph_field(skeleton.empty() ? std::string_view(file) : std::string_view(base), [&](const Field& f) {
        Part p{f.whole};
        if (f.number == 5)
            if (const Stored s(f.bytes); s.packed() || s.mark == kPackMark) {
                const auto it = tensors.find(s.name);
                if (it == tensors.end()) fail("the pack lacks " + std::string(s.name));
                p.source = &it->second;
            }
        parts.push_back(std::move(p));
    }, &model);
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};
    auto work = [&] {
        try {
            for (size_t i; (i = next.fetch_add(1)) < parts.size();) if (parts[i].source) parts[i].data = parts[i].source->unpacked();
        } catch (const std::exception&) { failed = true; }
    };
    std::vector<std::thread> threads;
    for (unsigned t = 1; t < std::min(8U, std::thread::hardware_concurrency()); ++t) threads.emplace_back(work);
    work();
    for (auto& t : threads) t.join();
    if (failed) fail("damaged file " + pack.string());

    auto varint_size = [](std::uint64_t v) { size_t n = 1; while (v >= 128) { v >>= 7; ++n; } return n; };
    size_t size = 0;
    for (const auto& p : parts) size += p.source ? 1 + varint_size(p.data.size()) + p.data.size() : p.whole.size();
    model.reserve(model.size() + size + 16);
    put_varint(model, 7U << 3 | 2U);
    put_varint(model, size);
    for (auto& p : parts) {
        if (p.source) { put_bytes(model, 5, p.data); p.data = {}; }
        else model.append(p.whole);
    }
    return model;
}

std::string make_skeleton(const std::filesystem::path& optimized, const std::string& unpacked,
                          const std::filesystem::path& pack) {
    const std::string file = read_file(optimized), packed = read_file(pack);
    const auto tensors = packed_tensors(packed);
    std::unordered_map<std::string_view, std::string_view> weights;  // what unpack_encoder() will fill in
    each_graph_field(unpacked, [&](const Field& f) {
        if (f.number == 5) if (const Stored s(f.bytes); tensors.count(s.name)) weights.emplace(s.name, s.raw);
    });
    std::string model, graph;
    each_graph_field(file, [&](const Field& f) {
        if (f.number == 5)
            if (const Stored s(f.bytes); weights.count(s.name) && weights.at(s.name) == s.raw && tensors.at(s.name).dims == s.dims) {
                put_bytes(graph, 5, s.with({}, kPackMark));
                return;
            }
        graph.append(f.whole);
    }, &model);
    put_bytes(model, 7, graph);
    return model;
}
} // namespace captions::detail

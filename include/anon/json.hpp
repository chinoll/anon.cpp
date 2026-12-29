#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace anon {

// ============================================================================
// Zero-dependency JSON DOM, Parser, and Fast Serializer
// Supports full RFC 8259 strings (incl. UTF-16 surrogate pairs), numbers, arrays, objects.
// ============================================================================
struct JsonValue {
    enum Type { Null, Bool, Int, Double, String, Array, Object };

    Type type = Null;
    bool bval = false;
    int64_t ival = 0;
    double dval = 0.0;
    std::string sval;
    std::vector<JsonValue> aval;
    std::unordered_map<std::string, JsonValue> oval;

    static JsonValue make_null() { return JsonValue{}; }
    static JsonValue make_bool(bool b) { JsonValue v; v.type = Bool; v.bval = b; return v; }
    static JsonValue make_int(int64_t x) { JsonValue v; v.type = Int; v.ival = x; return v; }
    static JsonValue make_double(double x) { JsonValue v; v.type = Double; v.dval = x; return v; }
    static JsonValue make_string(std::string s) {
        JsonValue v; v.type = String; v.sval = std::move(s); return v;
    }
    static JsonValue make_array(std::vector<JsonValue> a = {}) {
        JsonValue v; v.type = Array; v.aval = std::move(a); return v;
    }
    static JsonValue make_object() {
        JsonValue v; v.type = Object; return v;
    }

    bool is_null() const { return type == Null; }
    bool is_bool() const { return type == Bool; }
    bool is_int() const { return type == Int; }
    bool is_number() const { return type == Int || type == Double; }
    bool is_string() const { return type == String; }
    bool is_array() const { return type == Array; }
    bool is_object() const { return type == Object; }

    bool contains(const std::string& k) const {
        return type == Object && oval.find(k) != oval.end();
    }

    const JsonValue& at(const std::string& k) const {
        if (type != Object) throw std::runtime_error("JSON value is not an object (key=" + k + ")");
        auto it = oval.find(k);
        if (it == oval.end()) throw std::runtime_error("JSON missing key: " + k);
        return it->second;
    }

    const JsonValue* get(const std::string& k) const {
        if (type != Object) return nullptr;
        auto it = oval.find(k);
        return (it == oval.end()) ? nullptr : &it->second;
    }

    int64_t as_int(int64_t fallback = 0) const {
        if (type == Int) return ival;
        if (type == Double) return static_cast<int64_t>(dval);
        return fallback;
    }

    double as_double(double fallback = 0.0) const {
        if (type == Double) return dval;
        if (type == Int) return static_cast<double>(ival);
        return fallback;
    }

    bool as_bool(bool fallback = false) const {
        return (type == Bool) ? bval : fallback;
    }

    std::string as_string(const std::string& fallback = "") const {
        return (type == String) ? sval : fallback;
    }

    int64_t get_int(const std::string& k, int64_t def) const {
        const auto* p = get(k);
        return (p && p->is_number()) ? p->as_int(def) : def;
    }

    double get_double(const std::string& k, double def) const {
        const auto* p = get(k);
        return (p && p->is_number()) ? p->as_double(def) : def;
    }

    bool get_bool(const std::string& k, bool def) const {
        const auto* p = get(k);
        return (p && p->is_bool()) ? p->bval : def;
    }

    std::string get_string(const std::string& k, const std::string& def = "") const {
        const auto* p = get(k);
        return (p && p->is_string()) ? p->sval : def;
    }

    void set(const std::string& k, JsonValue v) {
        if (type != Object) type = Object;
        oval[k] = std::move(v);
    }

    void push(JsonValue v) {
        if (type != Array) type = Array;
        aval.push_back(std::move(v));
    }

    std::string dump() const;
};

JsonValue parse_json(const char* data, size_t len);
JsonValue parse_json_str(const std::string& s);
JsonValue parse_json_file(const std::string& path);

std::string json_escape(const std::string& s);
void append_json_escaped(std::string& out, const std::string& s);
void sanitize_utf8_inplace(std::string& s);

} // namespace anon

#pragma once

#include <cstddef>
#include <initializer_list>
#include <iosfwd>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace argparse {

class ArgumentParser {
public:
    explicit ArgumentParser(std::string description = {});

    // A bare name registers a positional argument. It can also alias a named option.
    // Bound variables must outlive the parser. Their initial values become defaults.
    using Names = std::initializer_list<std::string_view>;

    void add_argument(Names names, int& value, std::string help,
                      std::optional<int> minimum = std::nullopt);
    void add_argument(Names names, bool& value, std::string help);
    void add_argument(Names names, std::string& value, std::string help,
                      std::initializer_list<std::string_view> choices = {});
    void add_flag(Names names, bool& value, std::string help,
                  std::string_view on = "1", std::string_view off = "0");

    // Returns 0 for help and 2 for a usage error. On success, updates the bound values
    // and returns nullopt. Positionals fill arguments without a named option, in registration order.
    [[nodiscard]] std::optional<int> parse_args(int argc, const char* const argv[]) const;

private:
    using Target = std::variant<int*, bool*, std::string*>;
    using Value = std::variant<int, bool, std::string>;

    struct Argument {
        Target target;
        Value default_value;
        std::string help;
        std::vector<std::string> options;
        std::string positional;
        std::vector<std::string> choices;
        std::optional<int> minimum;
        bool flag = false;

        [[nodiscard]] std::string metavar() const;
        [[nodiscard]] std::string default_label() const;
        [[nodiscard]] Value parse(std::string_view name, std::string_view text) const;
    };

    Argument& add(Names names, Target target, Value default_value, std::string help);
    [[nodiscard]] std::optional<std::size_t> find_option(std::string_view name) const;
    void print_usage(std::ostream& out, std::string_view program) const;
    void print_help(std::string_view program) const;

    std::string description_;
    std::vector<Argument> arguments_;
};

}  // namespace argparse

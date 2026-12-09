#include "argparser.hpp"

#include <algorithm>
#include <charconv>
#include <iostream>
#include <stdexcept>
#include <system_error>
#include <type_traits>
#include <utility>

namespace argparse {
namespace {

bool looks_like_option(std::string_view text) {
    return text.size() > 1 && text.front() == '-' &&
           text.find_first_not_of("0123456789", 1) != std::string_view::npos;
}

}  // namespace

ArgumentParser::ArgumentParser(std::string description)
    : description_(std::move(description)) {}

ArgumentParser::Argument& ArgumentParser::add(Names names, Target target,
                                               Value default_value, std::string help) {
    Argument argument{target, std::move(default_value), std::move(help), {}, {}, {}, {}};
    for (const std::string_view name : names) {
        if (name.empty() || name.find_first_of("= \t\r\n") != std::string_view::npos) {
            throw std::invalid_argument("invalid argument name");
        }
        if (name.front() == '-') {
            const bool long_option = name.starts_with("--");
            const bool valid = long_option ? name.size() > 2 && name[2] != '-'
                                           : name.size() == 2 && looks_like_option(name);
            if (!valid || name == "-h" || name == "--help" || find_option(name) ||
                std::ranges::find(argument.options, name) != argument.options.end()) {
                throw std::invalid_argument("invalid or duplicate option '" + std::string(name) + "'");
            }
            argument.options.emplace_back(name);
        } else {
            if (!argument.positional.empty() ||
                std::ranges::any_of(arguments_, [name](const Argument& existing) {
                    return existing.positional == name;
                })) {
                throw std::invalid_argument("duplicate positional argument '" + std::string(name) + "'");
            }
            argument.positional = name;
        }
    }
    if (argument.options.empty() && argument.positional.empty()) {
        throw std::invalid_argument("argument requires a name");
    }
    return arguments_.emplace_back(std::move(argument));
}

void ArgumentParser::add_argument(Names names, int& value, std::string help,
                                  std::optional<int> minimum) {
    add(names, &value, value, std::move(help)).minimum = minimum;
}

void ArgumentParser::add_argument(Names names, bool& value, std::string help) {
    add(names, &value, value, std::move(help)).choices = {"0", "1"};
}

void ArgumentParser::add_argument(Names names, std::string& value, std::string help,
                                  std::initializer_list<std::string_view> choices) {
    add(names, &value, value, std::move(help)).choices.assign(choices.begin(), choices.end());
}

void ArgumentParser::add_flag(Names names, bool& value, std::string help,
                              std::string_view on, std::string_view off) {
    if (on == off) {
        throw std::invalid_argument("a flag's positional values must be distinct");
    }
    auto& argument = add(names, &value, value, std::move(help));
    argument.choices = {std::string(off), std::string(on)};
    argument.flag = true;
}

std::string ArgumentParser::Argument::metavar() const {
    if (choices.empty()) {
        return std::holds_alternative<int>(default_value) ? "INT" : "VALUE";
    }
    std::string result = "{";
    for (const auto& choice : choices) {
        if (result.size() > 1) {
            result += ',';
        }
        result += choice;
    }
    result += '}';
    return result;
}

std::string ArgumentParser::Argument::default_label() const {
    if (const auto* value = std::get_if<int>(&default_value)) {
        return std::to_string(*value);
    }
    if (const auto* value = std::get_if<bool>(&default_value)) {
        if (flag && positional.empty()) {
            return *value ? "true" : "false";
        }
        return choices[*value];
    }
    return std::get<std::string>(default_value);
}

ArgumentParser::Value ArgumentParser::Argument::parse(std::string_view name,
                                                     std::string_view text) const {
    const std::string prefix = "argument " + std::string(name) + ": ";
    if (std::holds_alternative<int>(default_value)) {
        auto digits = text;
        if (digits.starts_with('+')) {
            digits.remove_prefix(1);
            if (digits.starts_with('-')) {
                throw std::invalid_argument(prefix + "invalid integer '" + std::string(text) + "'");
            }
        }
        int value = 0;
        if (!digits.empty()) {
            const auto end = digits.data() + digits.size();
            const auto [ptr, ec] = std::from_chars(digits.data(), end, value);
            if (ec == std::errc{} && ptr == end) {
                if (minimum && value < *minimum) {
                    throw std::invalid_argument(prefix + "must be at least " + std::to_string(*minimum));
                }
                return value;
            }
        }
        throw std::invalid_argument(prefix + "invalid integer '" + std::string(text) + "'");
    }
    if (!choices.empty() && std::ranges::find(choices, text) == choices.end()) {
        throw std::invalid_argument(prefix + "invalid choice '" + std::string(text) +
                                    "' (choose from " + metavar() + ')');
    }
    if (std::holds_alternative<bool>(default_value)) {
        return text == choices[1];
    }
    return std::string(text);
}

std::optional<std::size_t> ArgumentParser::find_option(std::string_view name) const {
    for (std::size_t i = 0; i < arguments_.size(); ++i) {
        const auto& options = arguments_[i].options;
        if (std::ranges::find(options, name) != options.end()) {
            return i;
        }
    }
    return std::nullopt;
}

std::optional<int> ArgumentParser::parse_args(int argc, const char* const argv[]) const {
    std::string_view program = argc > 0 ? argv[0] : "program";
    if (const auto slash = program.find_last_of("/\\"); slash != std::string_view::npos) {
        program.remove_prefix(slash + 1);
    }

    std::vector<std::optional<Value>> values(arguments_.size());
    std::vector<std::string_view> positionals;
    bool options_enabled = true;

    try {
        for (int i = 1; i < argc; ++i) {
            const std::string_view token = argv[i];
            if (options_enabled && token == "--") {
                options_enabled = false;
                continue;
            }
            if (!options_enabled || !looks_like_option(token)) {
                positionals.push_back(token);
                continue;
            }

            const bool long_option = token.starts_with("--");
            const auto equals = token.find('=');
            for (std::size_t pos = 1; pos < token.size(); ++pos) {
                const char short_name[] = {'-', token[pos]};
                const std::string_view name = long_option ? token.substr(0, equals)
                                                          : std::string_view(short_name, 2);
                const auto end = long_option ? name.size() : pos + 1;
                auto suffix = token.substr(end);

                if (name == "-h" || name == "--help") {
                    if (suffix.starts_with('=')) {
                        throw std::invalid_argument("argument " + std::string(name) + " takes no value");
                    }
                    print_help(program);
                    return 0;
                }

                const auto index = find_option(name);
                if (!index) {
                    throw std::invalid_argument("unrecognized option '" + std::string(name) + "'");
                }
                const auto& argument = arguments_[*index];
                if (argument.flag) {
                    if (suffix.starts_with('=')) {
                        throw std::invalid_argument("argument " + std::string(name) + " takes no value");
                    }
                    values[*index] = true;
                    if (long_option) {
                        break;
                    }
                    continue;
                }

                if (suffix.starts_with('=')) {
                    suffix.remove_prefix(1);
                } else if (suffix.empty()) {
                    if (i + 1 >= argc || looks_like_option(argv[i + 1])) {
                        throw std::invalid_argument("argument " + std::string(name) + " expects a value");
                    }
                    suffix = argv[++i];
                }
                values[*index] = argument.parse(name, suffix);
                break;
            }
        }

        // Named options reserve their argument regardless of where they appear.
        auto positional = positionals.begin();
        for (std::size_t i = 0; i < arguments_.size() && positional != positionals.end(); ++i) {
            const auto& argument = arguments_[i];
            if (!argument.positional.empty() && !values[i]) {
                values[i] = argument.parse(argument.positional, *positional++);
            }
        }
        if (positional != positionals.end()) {
            throw std::invalid_argument("unexpected positional argument '" + std::string(*positional) + "'");
        }
    } catch (const std::invalid_argument& error) {
        print_usage(std::cerr, program);
        std::cerr << program << ": error: " << error.what() << '\n';
        return 2;
    }

    for (std::size_t i = 0; i < arguments_.size(); ++i) {
        const auto& argument = arguments_[i];
        auto value = values[i] ? std::move(*values[i]) : argument.default_value;
        std::visit([&value](auto* target) {
            using Type = std::remove_reference_t<decltype(*target)>;
            *target = std::get<Type>(std::move(value));
        }, argument.target);
    }
    return std::nullopt;
}

void ArgumentParser::print_usage(std::ostream& out, std::string_view program) const {
    out << "usage: " << program << " [-h]";
    for (const auto& argument : arguments_) {
        if (!argument.options.empty()) {
            out << " [" << argument.options.back();
            if (!argument.flag) {
                out << ' ' << argument.metavar();
            }
            out << ']';
        }
    }
    for (const auto& argument : arguments_) {
        if (!argument.positional.empty()) {
            out << " [" << argument.positional << ']';
        }
    }
    out << '\n';
}

void ArgumentParser::print_help(std::string_view program) const {
    print_usage(std::cout, program);
    if (!description_.empty()) {
        std::cout << '\n' << description_ << '\n';
    }

    auto print_description = [](const Argument& argument) {
        std::cout << "\n      " << argument.help
                  << " (default: " << argument.default_label() << ")\n";
    };
    std::cout << "\noptions:\n"
              << "  -h, --help\n"
              << "      Show this help message and exit.\n";
    for (const auto& argument : arguments_) {
        if (argument.options.empty()) {
            continue;
        }
        std::cout << "  ";
        for (std::size_t i = 0; i < argument.options.size(); ++i) {
            if (i > 0) {
                std::cout << ", ";
            }
            std::cout << argument.options[i];
            if (!argument.flag) {
                std::cout << ' ' << argument.metavar();
            }
        }
        print_description(argument);
    }
    if (std::ranges::any_of(arguments_, [](const Argument& argument) {
            return !argument.positional.empty();
        })) {
        std::cout << "\npositional arguments:\n";
        for (const auto& argument : arguments_) {
            if (!argument.positional.empty()) {
                std::cout << "  " << argument.positional << ' ' << argument.metavar();
                print_description(argument);
            }
        }
    }
}

}  // namespace argparse

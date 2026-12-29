// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- socketaddr.h - Clean-Room OCaml 5.5.2 Socket Address Union ABI ---===//
/**
 * @file socketaddr.h
 * @brief Portable POSIX / Winsock2 `sock_addr_union` storage for `Unix.sockaddr` C stubs.
 */

#ifndef OLANG_CAML_SOCKETADDR_H
#define OLANG_CAML_SOCKETADDR_H

#include <caml/mlvalues.h>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
/** Excludes legacy `<winsock.h>` and non-essential Win32 headers when `<winsock2.h>` includes `<windows.h>`. */
#define WIN32_LEAN_AND_MEAN
#endif
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 5105)
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
/** Socket address byte-length parameter type on Windows (`int`). */
typedef int socklen_param_type;
#else
#include <sys/types.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <netinet/in.h>
/** Socket address byte-length parameter type on POSIX (`socklen_t`). */
typedef socklen_t socklen_param_type;
#endif

#ifdef __cplusplus
extern "C" {
#endif

/** Tagged union large enough to hold IPv4, IPv6, Unix-domain, or generic `sockaddr_storage` addresses. */
union sock_addr_union {
    /** Generic socket address family header. */
    struct sockaddr s_gen;
    /** IPv4 internet socket address. */
    struct sockaddr_in s_inet;
    /** IPv6 internet socket address. */
    struct sockaddr_in6 s_inet6;
#if !defined(_WIN32)
    /** POSIX local Unix-domain socket address. */
    struct sockaddr_un s_unix;
#endif
    /** Full maximum-sized socket address storage. */
    struct sockaddr_storage s_storage;
};

/**
 * @brief Decodes OCaml `Unix.sockaddr` `vaddr` into OS `*saddr` and writes its byte length to `*slen`.
 * @param vaddr OCaml `ADDR_UNIX(path)` or `ADDR_INET(inet_addr, port)` block `value`.
 * @param saddr Destination `union sock_addr_union *` buffer.
 * @param slen Output byte-length pointer (`socklen_param_type *`).
 */
CAMLextern void caml_unix_get_sockaddr(
    value vaddr,
    union sock_addr_union *saddr,
    socklen_param_type *slen
);

/**
 * @brief Allocates an OCaml `Unix.sockaddr` value from OS `*saddr` of `slen` bytes.
 * @param saddr Source `const union sock_addr_union *` buffer.
 * @param slen Byte length of `*saddr`.
 * @param close_on_error Optional file descriptor to close on error (`-1` if none).
 * @return Allocated OCaml `Unix.sockaddr` `value`.
 */
CAMLextern value caml_unix_alloc_sockaddr(
    const union sock_addr_union *saddr,
    socklen_param_type slen,
    int close_on_error
);

#ifndef CAML_NAME_SPACE
/** Legacy `<caml/socketaddr.h>` alias for `caml_unix_get_sockaddr`. */
#define get_sockaddr caml_unix_get_sockaddr
/** Legacy `<caml/socketaddr.h>` alias for `caml_unix_alloc_sockaddr`. */
#define alloc_sockaddr caml_unix_alloc_sockaddr
#endif

#ifdef __cplusplus
}
#endif

#endif /* OLANG_CAML_SOCKETADDR_H */

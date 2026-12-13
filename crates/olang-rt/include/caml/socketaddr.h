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
#include <winsock2.h>
#include <ws2tcpip.h>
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

#ifdef __cplusplus
}
#endif

#endif /* OLANG_CAML_SOCKETADDR_H */
